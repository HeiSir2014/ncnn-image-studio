import { lazy, Suspense, useEffect, useMemo, useRef, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  Activity,
  ArrowDown,
  ArrowRight,
  ArrowUp,
  CheckCircle2,
  Clapperboard,
  Film,
  FolderKanban,
  GitBranch,
  LayoutGrid,
  Mic,
  Pause,
  Play,
  Plus,
  SkipBack,
  SkipForward,
  Sparkles,
  Trash2,
  Wand2,
} from "lucide-react";
import { api, resolveMediaUrl, resolveThumbUrl } from "../api/client";
import type { HealthResponse, ProjectRecord, StoryboardShot } from "../api/types";
import { SmartImage } from "../components/SmartImage";
import { StudioVideoPlayer } from "../components/StudioVideoPlayer";
import {
  computeShotAudioSignature,
  computeShotKeyframeSignature,
  computeShotVideoSignature,
} from "../lib/generationGuard";
import {
  getTrialDefaultVideoRes,
  isImageTierAllowed,
  isVideoResolutionAllowed,
  useTrialPolicyStore,
} from "../lib/trialPolicy";
import { showToast } from "../stores/toastStore";
import { useWorkbenchStore } from "../stores/workbenchStore";

const StoryboardNodeCanvas = lazy(() =>
  import("../components/StoryboardNodeCanvas").then((m) => ({ default: m.StoryboardNodeCanvas }))
);

interface StoryboardPageProps {
  health?: HealthResponse;
}

interface DirectorPipelineTemplate {
  id: string;
  title: string;
  badge: string;
  summary: string;
  stages: string[];
  defaultBrief: string;
  shotPresets: Array<{ title: string; promptSuffix: string; durationSec: number }>;
}

const DIRECTOR_TEMPLATES: DirectorPipelineTemplate[] = [
  {
    id: "portrait-editorial",
    title: "写实人像写真精修流水线",
    badge: "人像写真",
    summary: "DeepSeek 电影胶片布光润色 → Qwen 2.1 + Lenovo LoRA → Kandinsky-SR ×2 皮肤纹理精修。",
    stages: ["1. 创意与人设", "2. DeepSeek 润色审阅", "3. 批量出图与选片", "4. Kandinsky-SR ×2 成片"],
    defaultBrief: "清晨窗边自然光下的东亚年轻女性中近景写真，米白针织开衫，自然哑光肤质与细碎发丝",
    shotPresets: [
      { title: "镜头 1 · 窗边半身主视觉", promptSuffix: "，中近景半身肖像，自然散射光，浅灰素墙", durationSec: 3.7 },
      { title: "镜头 2 · 侧脸回眸特写", promptSuffix: "，近景侧脸回眸微笑特写，发丝透光，浅景深", durationSec: 3.7 },
      { title: "镜头 3 · 环境氛围全身", promptSuffix: "，中景室内木桌咖啡杯氛围构图，自然松弛感", durationSec: 5.2 },
    ],
  },
  {
    id: "product-kv",
    title: "商业产品 KV 与透明素材流水线",
    badge: "商业电商",
    summary: "锁定材质与光影 → 生成高定主 KV + 细节特写 → 一键 Kandinsky-SR 强度5 + BiRefNet 透明抠图。",
    stages: ["1. 产品定位", "2. 商业布光脚本", "3. 多角度 KV 渲染", "4. 超清细节 + 抠图"],
    defaultBrief: "高端磨砂玻璃精华瓶，置身清透水面涟漪与白色大理石台面，棚拍硬软结合轮廓光",
    shotPresets: [
      { title: "镜头 1 · 英雄主 KV 正面", promptSuffix: "，居中对称商业海报构图，顶部留白", durationSec: 3.0 },
      { title: "镜头 2 · 材质微距特写", promptSuffix: "，微距45度斜角特写，玻璃折射高光与水珠细节", durationSec: 3.0 },
    ],
  },
  {
    id: "character-series",
    title: "角色一致性多场景剧照流水线",
    badge: "IP 一致性",
    summary: "绑定资产库角色锚点，跨 3 个不同时间/天气场景生成一致人物剧照，直接衔接到短剧分镜。",
    stages: ["1. 绑定角色卡", "2. 多场景分镜词", "3. 一致性出图审片", "4. 导出分镜板"],
    defaultBrief: "身着青色宋制汉服的少女行走在江南古城，人物五官与发饰完全一致",
    shotPresets: [
      { title: "场 1 · 清晨石桥薄雾", promptSuffix: "，清晨江南青石拱桥，薄雾缭绕，中景", durationSec: 5.2 },
      { title: "场 2 · 午后茶楼窗畔", promptSuffix: "，木质雕花茶楼临河窗边品茶，柔光近景", durationSec: 5.2 },
      { title: "场 3 · 细雨长巷提灯", promptSuffix: "，黄昏细雨青石板巷，手提暖黄灯笼回眸", durationSec: 6.6 },
    ],
  },
  {
    id: "short-drama-60s",
    title: "音画短剧全流程导演流水线",
    badge: "H3 + TTS",
    summary: "OpenMontage 式分阶段审批：剧本拆镜 → 首帧定妆 → H3 音画视频 + Qwen3-TTS 配音 → 无损拼接成片。",
    stages: ["1. 剧本创意", "2. AI 拆解分镜", "3. 逐镜首帧与 H3 拍摄", "4. 全片无损拼接"],
    defaultBrief: "赛博雨夜重庆立交桥，年轻女侦探站在天台俯瞰霓虹车流，转身推开霓虹雨幕中的旧书店木门",
    shotPresets: [
      { title: "镜头 1 · 雨夜天台远景建立", promptSuffix: "，航拍缓慢推近，霓虹倒映湿润地面，细雨声与远处车流声", durationSec: 5.2 },
      { title: "镜头 2 · 人物特写与内心独白", promptSuffix: "，中近景侧逆光，雨水滑落透明雨伞边缘，冷静坚定的神情", durationSec: 5.2 },
      { title: "镜头 3 · 推门入店转场", promptSuffix: "，跟随镜头推开旧书店木门，门铃清脆作响，暖黄室内灯光对比冷雨夜", durationSec: 6.6 },
    ],
  },
];

export function StoryboardPage({ health }: StoryboardPageProps) {
  const qc = useQueryClient();
  const wb = useWorkbenchStore();

  const [tab, setTab] = useState<"board" | "nodes" | "backlot" | "pipelines">("board");
  const [activeProjectId, setActiveProjectId] = useState<string>("");
  const [seriesFilter, setSeriesFilter] = useState<string>("all");
  const [newProjName, setNewProjName] = useState("");
  const [newProjSeries, setNewProjSeries] = useState("");
  const [shotBusyId, setShotBusyId] = useState<string | null>(null);
  const [concatBusy, setConcatBusy] = useState(false);
  const [finalCutUrl, setFinalCutUrl] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [localShotsByProj, setLocalShotsByProj] = useState<Record<string, StoryboardShot[]>>({});
  const [shotPreviewMode, setShotPreviewMode] = useState<Record<string, "video" | "keyframe">>({});
  const trialPolicy = useTrialPolicyStore((s) => s.policy);
  const [defaultImageResolution, setDefaultImageResolution] = useState<"512" | "1K" | "2K">("1K");
  const [defaultVideoModel, setDefaultVideoModel] = useState<string>("minimax-h3-video");
  const [defaultVideoResolution, setDefaultVideoResolution] = useState<"360P" | "480P" | "720P" | "1080P">(
    () => (useTrialPolicyStore.getState().policy ? getTrialDefaultVideoRes(useTrialPolicyStore.getState().policy) : "720P")
  );
  const saveDebounceRef = useRef<number | null>(null);

  useEffect(() => {
    if (!trialPolicy) return;
    if (!isImageTierAllowed(defaultImageResolution, "16:9", trialPolicy)) {
      setDefaultImageResolution("1K");
    }
    if (!isVideoResolutionAllowed(defaultVideoResolution, trialPolicy)) {
      setDefaultVideoResolution(getTrialDefaultVideoRes(trialPolicy));
    }
  }, [trialPolicy, defaultImageResolution, defaultVideoResolution]);

  useEffect(() => {
    return () => {
      if (saveDebounceRef.current !== null) window.clearTimeout(saveDebounceRef.current);
    };
  }, []);

  const videoAvailable = Boolean(health?.videoAvailable ?? health?.cluster?.videoAvailable);

  // Backlot Production Replay state
  const [replayIdx, setReplayIdx] = useState(0);
  const [replayPlaying, setReplayPlaying] = useState(false);

  // OpenMontage Guided Pipeline state
  const [selectedTpl, setSelectedTpl] = useState<DirectorPipelineTemplate>(DIRECTOR_TEMPLATES[0]);
  const [brief, setBrief] = useState(DIRECTOR_TEMPLATES[0].defaultBrief);
  const [pipelineStage, setPipelineStage] = useState<number>(1);
  const [draftShots, setDraftShots] = useState<StoryboardShot[]>([]);
  const [pipelineBusy, setPipelineBusy] = useState(false);

  const projectsQuery = useQuery({
    queryKey: ["projects"],
    queryFn: () => api.listProjects(),
  });

  const assetsQuery = useQuery({
    queryKey: ["studio-assets"],
    queryFn: () => api.listStudioAssets(),
  });

  const saveProjMut = useMutation({
    mutationFn: (proj: Partial<ProjectRecord> & { name: string }) => api.saveProject(proj),
    onSuccess: (res) => {
      setActiveProjectId(res.item.id);
      void qc.invalidateQueries({ queryKey: ["projects"] });
    },
  });

  const deleteProjMut = useMutation({
    mutationFn: (id: string) => api.deleteProject(id),
    onSuccess: () => {
      setActiveProjectId("");
      void qc.invalidateQueries({ queryKey: ["projects"] });
    },
  });

  const projects = projectsQuery.data?.items ?? [];
  const uniqueSeries = useMemo(() => {
    const set = new Set<string>();
    for (const p of projects) {
      if (p.series?.trim()) set.add(p.series.trim());
    }
    return [...set];
  }, [projects]);

  const filteredProjects = useMemo(() => {
    if (seriesFilter === "all") return projects;
    return projects.filter((p) => (p.series || "").trim() === seriesFilter);
  }, [projects, seriesFilter]);

  const activeProjectBase = useMemo(
    () =>
      filteredProjects.find((p) => p.id === activeProjectId) ??
      projects.find((p) => p.id === activeProjectId) ??
      filteredProjects[0] ??
      projects[0] ??
      null,
    [filteredProjects, projects, activeProjectId]
  );
  const activeProject = useMemo(() => {
    if (!activeProjectBase) return null;
    const localShots = localShotsByProj[activeProjectBase.id];
    return localShots ? { ...activeProjectBase, shots: localShots } : activeProjectBase;
  }, [activeProjectBase, localShotsByProj]);
  const assets = assetsQuery.data?.items ?? [];

  // Auto-advance Production Replay timer in Backlot view
  useEffect(() => {
    if (!replayPlaying || tab !== "backlot" || !activeProject || activeProject.shots.length === 0) {
      return;
    }
    const current = activeProject.shots[replayIdx % activeProject.shots.length];
    const ms = Math.max(2000, Math.round((current?.durationSec || 3.5) * 1000));
    const timer = window.setTimeout(() => {
      setReplayIdx((i) => {
        const next = i + 1;
        if (next >= activeProject.shots.length) {
          setReplayPlaying(false);
          return 0;
        }
        return next;
      });
    }, ms);
    return () => window.clearTimeout(timer);
  }, [replayPlaying, replayIdx, tab, activeProject]);

  const updateProjectShots = (nextShots: StoryboardShot[], immediate = false) => {
    if (!activeProject) return;
    const projSnapshot = { ...activeProject, shots: nextShots };
    setLocalShotsByProj((prev) => ({ ...prev, [activeProject.id]: nextShots }));
    if (saveDebounceRef.current !== null) {
      window.clearTimeout(saveDebounceRef.current);
      saveDebounceRef.current = null;
    }
    if (immediate) {
      saveProjMut.mutate(projSnapshot);
    } else {
      saveDebounceRef.current = window.setTimeout(() => {
        saveDebounceRef.current = null;
        saveProjMut.mutate(projSnapshot);
      }, 450);
    }
  };

  const addBlankShot = () => {
    if (!activeProject) return;
    const shot: StoryboardShot = {
      id: crypto.randomUUID(),
      title: `镜头 ${activeProject.shots.length + 1}`,
      prompt: "",
      durationSec: 5.2,
      assetIds: [],
      status: "draft",
    };
    updateProjectShots([...activeProject.shots, shot], true);
  };

  const patchShot = (shotId: string, partial: Partial<StoryboardShot>, immediate = false) => {
    if (!activeProject) return;
    updateProjectShots(
      activeProject.shots.map((s) => (s.id === shotId ? { ...s, ...partial } : s)),
      immediate
    );
  };

  const moveShot = (idx: number, dir: -1 | 1) => {
    if (!activeProject) return;
    const target = idx + dir;
    if (target < 0 || target >= activeProject.shots.length) return;
    const copy = [...activeProject.shots];
    const [it] = copy.splice(idx, 1);
    copy.splice(target, 0, it);
    updateProjectShots(copy, true);
  };

  const updateProjectMeta = (partial: Partial<Pick<ProjectRecord, "aspectRatio" | "defaultModel">>) => {
    if (!activeProject) return;
    saveProjMut.mutate({ ...activeProject, ...partial });
    showToast("已更新项目默认输出规格", "info", 1800);
  };

  const renderShotKeyframe = async (shot: StoryboardShot) => {
    if (!activeProject || !shot.prompt.trim() || shotBusyId) return;
    const sig = computeShotKeyframeSignature(activeProject, shot, defaultImageResolution);
    const isUnchanged = Boolean(shot.firstFrameUrl && (!shot.lastKeyframeSig || shot.lastKeyframeSig === sig));
    if (isUnchanged) {
      const ok = confirm(
        `镜头「${shot.title}」首帧已生成且提示词/分辨率参数未变更。\n\n如需修改请先编辑提示词、画幅、清晰度或 Seed；确定仍要重复生成覆盖吗？`
      );
      if (!ok) return;
    }
    setShotBusyId(shot.id);
    setError(null);
    try {
      const boundImages = shot.assetIds
        .map((aid) => assets.find((a) => a.id === aid)?.imageUrl)
        .filter((u): u is string => Boolean(u));
      const res = await api.streamGenerate(
        {
          model: shot.imageModel || activeProject.defaultModel || "qwen-image-2.1-turbo",
          prompt: shot.prompt.trim(),
          aspect_ratio: shot.aspectRatio || activeProject.aspectRatio || "16:9",
          resolution: shot.imageResolution || defaultImageResolution,
          seed: shot.seed?.trim() ? Number(shot.seed.trim()) : undefined,
          n: 1,
          output_format: "png",
          response_format: "url",
          images: boundImages.length > 0 ? boundImages : undefined,
        },
        {}
      );
      const url = res.items[0]?.url;
      if (url) {
        patchShot(shot.id, { firstFrameUrl: url, lastKeyframeSig: sig, status: "keyframe" }, true);
        showToast(`镜头「${shot.title}」首帧已生成`, "ok");
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setShotBusyId(null);
    }
  };

  const renderShotVideo = async (shot: StoryboardShot) => {
    if (!activeProject || !shot.prompt.trim() || shotBusyId) return;
    const sig = computeShotVideoSignature(activeProject, shot, {
      videoModel: defaultVideoModel,
      videoResolution: defaultVideoResolution,
    });
    const isUnchanged = Boolean(shot.videoUrl && (!shot.lastVideoSig || shot.lastVideoSig === sig));
    if (isUnchanged) {
      const ok = confirm(
        `镜头「${shot.title}」视频已拍摄且提示词/分辨率/时长未变更。\n\n如需调整请先编辑提示词、分辨率或 Seed；确定仍要重复拍摄覆盖吗？`
      );
      if (!ok) return;
    }
    setShotBusyId(shot.id);
    setError(null);
    try {
      const res = await api.generateVideo({
        model: shot.videoModel || defaultVideoModel,
        mode: shot.firstFrameUrl ? "fl2va" : "t2va",
        prompt: shot.prompt.trim(),
        aspect_ratio: shot.aspectRatio || activeProject.aspectRatio || "16:9",
        resolution: shot.videoResolution || defaultVideoResolution,
        duration: shot.durationSec || 5.2,
        seed: shot.seed?.trim() ? Number(shot.seed.trim()) : undefined,
        first_frame_url: shot.firstFrameUrl ?? undefined,
      });
      const url = res.url || res.data?.[0]?.url;
      if (url) {
        patchShot(shot.id, { videoUrl: url, lastVideoSig: sig, status: "rendered" }, true);
        showToast(`镜头「${shot.title}」视频已渲染完成`, "ok");
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setShotBusyId(null);
    }
  };

  const renderShotAudio = async (shot: StoryboardShot) => {
    if (!shot.dialogue?.trim() || shotBusyId) return;
    const sig = computeShotAudioSignature(shot);
    const isUnchanged = Boolean(shot.audioUrl && (!shot.lastAudioSig || shot.lastAudioSig === sig));
    if (isUnchanged) {
      const ok = confirm(`镜头「${shot.title}」配音已合成且对白未修改，确定要重新合成覆盖吗？`);
      if (!ok) return;
    }
    setShotBusyId(shot.id);
    setError(null);
    try {
      const boundVoice =
        shot.voiceId ||
        shot.assetIds.map((aid) => assets.find((a) => a.id === aid)?.voiceId).find(Boolean) ||
        "vivian";
      const res = await api.synthesizeSpeech({
        input: shot.dialogue.trim(),
        voice: boundVoice,
        response_format: "opus",
      });
      if (res.url) {
        patchShot(shot.id, { audioUrl: res.url, lastAudioSig: sig }, true);
        showToast(`镜头「${shot.title}」配音已合成`, "ok");
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setShotBusyId(null);
    }
  };

  const concatAllShots = async () => {
    if (!activeProject || concatBusy) return;
    const urls = activeProject.shots.map((s) => s.videoUrl).filter((u): u is string => Boolean(u));
    if (urls.length < 2) {
      setError("至少需要 2 个已渲染视频镜头才可无损拼接成片。");
      return;
    }
    setConcatBusy(true);
    setError(null);
    try {
      const res = await api.concatVideos(urls);
      if (res.url) {
        setFinalCutUrl(res.url);
        showToast(`已无损拼接 ${urls.length} 段镜头成片`, "ok");
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setConcatBusy(false);
    }
  };

  // Guided Pipeline Step 1 -> Step 2 (generate editable shot breakdown)
  const buildPipelineBreakdown = async () => {
    setPipelineBusy(true);
    setError(null);
    try {
      const shots: StoryboardShot[] = [];
      for (const preset of selectedTpl.shotPresets) {
        let finalPrompt = `${brief.trim()}${preset.promptSuffix}`;
        if (health?.deepseekConfigured) {
          try {
            const opt = await api.optimizePrompt({
              prompt: finalPrompt,
              aspect: "16:9",
              model_id: "qwen-image-2.1-turbo",
              language: "zh",
            });
            if (opt.prompt.trim()) finalPrompt = opt.prompt.trim();
          } catch {
            // fallback to template prompt if DeepSeek fails
          }
        }
        shots.push({
          id: crypto.randomUUID(),
          title: preset.title,
          prompt: finalPrompt,
          durationSec: preset.durationSec,
          assetIds: [],
          status: "draft",
        });
      }
      setDraftShots(shots);
      setPipelineStage(2);
    } finally {
      setPipelineBusy(false);
    }
  };

  const commitPipelineToProject = () => {
    saveProjMut.mutate(
      {
        name: `${selectedTpl.title} · ${new Date().toLocaleTimeString("zh-CN", { hour: "2-digit", minute: "2-digit" })}`,
        description: brief.trim(),
        aspectRatio: selectedTpl.id === "portrait-editorial" ? "3:4" : "16:9",
        defaultModel: "qwen-image-2.1-turbo",
        shots: draftShots,
      },
      {
        onSuccess: () => {
          setPipelineStage(1);
          setTab("board");
        },
      }
    );
  };

  return (
    <div className="flex min-h-0 flex-1 flex-col overflow-hidden">
      {/* Header Tabs: Dual-View Storyboard (Cards / Node Flow / Backlot / Guided Pipelines) */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-hairline)] bg-[var(--bg-panel)] px-3 py-2 sm:gap-3 sm:px-4 sm:py-2.5">
        <div className="no-scrollbar flex max-w-full items-center gap-2 overflow-x-auto">
          <Clapperboard className="hidden h-4 w-4 shrink-0 text-[var(--accent)] sm:block" />
          <div className="inline-flex shrink-0 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-0.5 text-xs">
            <button
              type="button"
              onClick={() => setTab("board")}
              className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 font-medium transition-colors ${
                tab === "board" ? "bg-[var(--accent)] text-white" : "text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
              }`}
            >
              <LayoutGrid className="h-3.5 w-3.5" />
              卡片分镜
            </button>
            <button
              type="button"
              onClick={() => setTab("nodes")}
              className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 font-medium transition-colors ${
                tab === "nodes" ? "bg-[var(--accent)] text-white" : "text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
              }`}
            >
              <GitBranch className="h-3.5 w-3.5" />
              节点画布 (Flow)
            </button>
            <button
              type="button"
              onClick={() => setTab("backlot")}
              className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 font-medium transition-colors ${
                tab === "backlot" ? "bg-[var(--accent)] text-white" : "text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
              }`}
            >
              <Activity className="h-3.5 w-3.5" />
              活分镜看板 (Backlot)
            </button>
            <button
              type="button"
              onClick={() => setTab("pipelines")}
              className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 font-medium transition-colors ${
                tab === "pipelines" ? "bg-[var(--accent)] text-white" : "text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
              }`}
            >
              <Wand2 className="h-3.5 w-3.5" />
              导演引导流水线
            </button>
          </div>
        </div>

        {tab !== "pipelines" && activeProject && (
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={addBlankShot}
              className="inline-flex items-center gap-1 rounded-md border border-[var(--border-strong)] bg-[var(--bg-surface)] px-2.5 py-1.5 text-xs font-medium text-[var(--ink-primary)] hover:border-[var(--accent)]"
            >
              <Plus className="h-3.5 w-3.5" />
              新增镜头卡
            </button>
            <button
              type="button"
              disabled={concatBusy}
              onClick={() => void concatAllShots()}
              className="btn-primary-glow inline-flex items-center gap-1 rounded-md px-3 py-1.5 text-xs font-semibold text-white disabled:opacity-50"
            >
              <Film className="h-3.5 w-3.5" />
              {concatBusy ? "拼接中…" : "全片无损拼接"}
            </button>
          </div>
        )}
      </div>

      {error && (
        <div className="border-b border-[var(--danger)]/40 bg-[var(--danger-soft)] px-4 py-2 text-xs text-[var(--danger)]">
          {error}
        </div>
      )}

      {tab !== "pipelines" ? (
        <div className="flex min-h-0 flex-1 flex-col overflow-hidden">
          {/* Series Filter + Project Tabs Strip */}
          <div className="flex flex-wrap items-center gap-2 border-b border-[var(--border-hairline)] bg-[var(--bg-panel)]/70 px-4 py-2">
            {uniqueSeries.length > 0 && (
              <div className="mr-1 flex items-center gap-1 border-r border-[var(--border-hairline)] pr-2.5">
                <FolderKanban className="h-3.5 w-3.5 text-[var(--ink-muted)]" />
                <button
                  type="button"
                  onClick={() => setSeriesFilter("all")}
                  className={`rounded-md px-2 py-0.5 text-xs ${
                    seriesFilter === "all"
                      ? "bg-[var(--accent-soft)] font-semibold text-[var(--accent)]"
                      : "text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                  }`}
                >
                  全部剧集
                </button>
                {uniqueSeries.map((ser) => (
                  <button
                    key={ser}
                    type="button"
                    onClick={() => setSeriesFilter(ser)}
                    className={`rounded-md px-2 py-0.5 text-xs ${
                      seriesFilter === ser
                        ? "bg-[var(--accent-soft)] font-semibold text-[var(--accent)]"
                        : "text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                    }`}
                  >
                    {ser}
                  </button>
                ))}
              </div>
            )}

            {filteredProjects.map((p) => (
              <div key={p.id} className="group inline-flex items-center">
                <button
                  type="button"
                  onClick={() => {
                    setActiveProjectId(p.id);
                    setReplayIdx(0);
                    setReplayPlaying(false);
                  }}
                  className={`rounded-md border px-2.5 py-1 text-xs font-medium transition-colors ${
                    activeProject?.id === p.id
                      ? "border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]"
                      : "border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                  }`}
                >
                  {p.series ? <span className="mr-1 opacity-70">[{p.series}]</span> : null}
                  {p.name}
                  <span className="font-mono-num ml-1.5 text-[11px] opacity-70">{p.shots.length} 镜</span>
                </button>
                <button
                  type="button"
                  onClick={() => {
                    if (confirm(`确认删除项目「${p.name}」？`)) deleteProjMut.mutate(p.id);
                  }}
                  aria-label={`删除项目 ${p.name}`}
                  className="ml-0.5 hidden p-1 text-[var(--ink-muted)] hover:text-[var(--danger)] group-hover:inline-flex"
                >
                  <Trash2 className="h-3 w-3" />
                </button>
              </div>
            ))}

            <form
              onSubmit={(e) => {
                e.preventDefault();
                if (!newProjName.trim()) return;
                saveProjMut.mutate({
                  name: newProjName.trim(),
                  series: newProjSeries.trim(),
                  aspectRatio: "16:9",
                  defaultModel: "qwen-image-2.1-turbo",
                  shots: [
                    {
                      id: crypto.randomUUID(),
                      title: "镜头 1 · 开场建立",
                      prompt: "",
                      durationSec: 5.2,
                      assetIds: [],
                      status: "draft",
                    },
                  ],
                });
                setNewProjName("");
                setNewProjSeries("");
              }}
              className="inline-flex flex-wrap items-center gap-1"
            >
              <input
                type="text"
                value={newProjSeries}
                onChange={(e) => setNewProjSeries(e.target.value)}
                placeholder="剧集/系列 (选填)"
                className="w-28 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-1 text-xs"
              />
              <input
                type="text"
                value={newProjName}
                onChange={(e) => setNewProjName(e.target.value)}
                placeholder="新分集项目名…"
                className="w-36 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-1 text-xs"
              />
              <button
                type="submit"
                className="rounded-md border border-dashed border-[var(--border-strong)] px-2.5 py-1 text-xs text-[var(--ink-secondary)] hover:border-[var(--accent)] hover:text-[var(--accent)]"
              >
                + 新建项目
              </button>
            </form>
          </div>

          {/* Project Default Output Spec Bar (Always editable before & after generation across all storyboard views) */}
          {activeProject && (
            <div
              data-testid="storyboard-spec-bar"
              className="flex flex-wrap items-center gap-x-3 gap-y-1.5 border-b border-[var(--border-hairline)] bg-[var(--bg-surface)]/80 px-4 py-1.5 text-[11px]"
            >
              <span className="font-semibold text-[var(--ink-secondary)]">项目输出规格</span>
              <label className="inline-flex items-center gap-1.5">
                <span className="text-[var(--ink-muted)]">首帧模型</span>
                <select
                  aria-label="项目默认首帧模型"
                  value={activeProject.defaultModel || "qwen-image-2.1-turbo"}
                  onChange={(e) => updateProjectMeta({ defaultModel: e.target.value })}
                  className="rounded border border-[var(--border-hairline)] bg-[var(--bg-panel)] px-2 py-0.5 text-[11px] text-[var(--ink-primary)]"
                >
                  {(health?.presets ?? []).length > 0 ? (
                    (health?.presets ?? []).map((p) => (
                      <option key={p.id} value={p.id}>
                        {p.label}
                      </option>
                    ))
                  ) : (
                    <option value={activeProject.defaultModel || "qwen-image-2.1-turbo"}>
                      {activeProject.defaultModel || "qwen-image-2.1-turbo"}
                    </option>
                  )}
                </select>
              </label>
              <label className="inline-flex items-center gap-1.5">
                <span className="text-[var(--ink-muted)]">画幅</span>
                <select
                  aria-label="项目默认画幅比例"
                  value={activeProject.aspectRatio || "16:9"}
                  onChange={(e) => updateProjectMeta({ aspectRatio: e.target.value })}
                  className="font-mono-num rounded border border-[var(--border-hairline)] bg-[var(--bg-panel)] px-2 py-0.5 text-[11px] text-[var(--ink-primary)]"
                >
                  {["16:9", "9:16", "4:3", "3:4", "1:1"].map((ar) => (
                    <option key={ar} value={ar}>
                      {ar}
                    </option>
                  ))}
                </select>
              </label>
              <label className="inline-flex items-center gap-1.5">
                <span className="text-[var(--ink-muted)]">首帧分辨率</span>
                <select
                  aria-label="项目默认首帧分辨率"
                  value={defaultImageResolution}
                  onChange={(e) => setDefaultImageResolution(e.target.value as "512" | "1K" | "2K")}
                  className="font-mono-num rounded border border-[var(--border-hairline)] bg-[var(--bg-panel)] px-2 py-0.5 text-[11px] text-[var(--ink-primary)]"
                >
                  <option value="512">512</option>
                  <option value="1K">1K</option>
                  <option value="2K" disabled={!isImageTierAllowed("2K", "16:9", trialPolicy)}>
                    2K{!isImageTierAllowed("2K", "16:9", trialPolicy) ? " (试用上限 1K)" : ""}
                  </option>
                </select>
              </label>
              <label className="inline-flex items-center gap-1.5">
                <span className="text-[var(--ink-muted)]">视频引擎</span>
                <select
                  aria-label="项目默认视频引擎"
                  value={defaultVideoModel}
                  onChange={(e) => setDefaultVideoModel(e.target.value)}
                  className="rounded border border-[var(--border-hairline)] bg-[var(--bg-panel)] px-2 py-0.5 text-[11px] text-[var(--ink-primary)]"
                >
                  <option value="minimax-h3-video">H3 标准 (8步)</option>
                  <option value="minimax-h3-video-pika6">H3 Pika6 (6步)</option>
                </select>
              </label>
              <label className="inline-flex items-center gap-1.5">
                <span className="text-[var(--ink-muted)]">视频清晰度</span>
                <select
                  aria-label="项目默认视频输出分辨率"
                  value={defaultVideoResolution}
                  onChange={(e) =>
                    setDefaultVideoResolution(e.target.value as "360P" | "480P" | "720P" | "1080P")
                  }
                  className="font-mono-num rounded border border-[var(--border-hairline)] bg-[var(--bg-panel)] px-2 py-0.5 text-[11px] text-[var(--ink-primary)]"
                >
                  <option value="360P">360P</option>
                  <option value="480P" disabled={!isVideoResolutionAllowed("480P", trialPolicy)}>
                    480P
                  </option>
                  <option value="720P" disabled={!isVideoResolutionAllowed("720P", trialPolicy)}>
                    720P{!isVideoResolutionAllowed("720P", trialPolicy) ? " (试用上限)" : ""}
                  </option>
                  <option value="1080P" disabled={!isVideoResolutionAllowed("1080P", trialPolicy)}>
                    1080P{!isVideoResolutionAllowed("1080P", trialPolicy) ? " (试用上限)" : ""}
                  </option>
                </select>
              </label>
            </div>
          )}

          {tab === "nodes" ? (
            !activeProject ? (
              <div className="flex flex-1 items-center justify-center p-8 text-xs text-[var(--ink-muted)]">
                请先在上方创建或选择一个分镜项目，再进入无限节点画布视图。
              </div>
            ) : (
              <div className="min-h-0 flex-1">
                <Suspense
                  fallback={
                    <div className="flex h-full items-center justify-center text-xs text-[var(--ink-muted)]">
                      正在加载节点画布引擎…
                    </div>
                  }
                >
                  <StoryboardNodeCanvas
                    project={activeProject}
                    assets={assets}
                    shotBusyId={shotBusyId}
                    videoAvailable={videoAvailable}
                    defaultImageResolution={defaultImageResolution}
                    defaultVideoModel={defaultVideoModel}
                    defaultVideoResolution={defaultVideoResolution}
                    onAddShot={addBlankShot}
                    onPatchShot={patchShot}
                    onRenderKeyframe={(shot) => void renderShotKeyframe(shot)}
                    onRenderVideo={(shot) => void renderShotVideo(shot)}
                    onRenderAudio={(shot) => void renderShotAudio(shot)}
                    onEditKeyframe={(shot) => {
                      if (shot.firstFrameUrl) {
                        wb.sendToEdit(shot.firstFrameUrl, undefined, shot.prompt);
                      }
                    }}
                  />
                </Suspense>
              </div>
            )
          ) : tab === "backlot" ? (
            !activeProject ? (
              <div className="flex flex-1 items-center justify-center p-8 text-xs text-[var(--ink-muted)]">
                请先在上方创建或选择一个分镜项目，以查看 Backlot 活分镜看板与生产回放。
              </div>
            ) : (
              (() => {
                const shots = activeProject.shots;
                const totalShots = shots.length;
                const keyframeDone = shots.filter((s) => Boolean(s.firstFrameUrl)).length;
                const videoDone = shots.filter((s) => Boolean(s.videoUrl)).length;
                const audioDone = shots.filter((s) => Boolean(s.audioUrl)).length;
                const totalSec = shots.reduce((acc, s) => acc + (Number(s.durationSec) || 0), 0);
                const completionPct =
                  totalShots > 0
                    ? Math.round(((keyframeDone * 0.4 + videoDone * 0.6) / totalShots) * 100)
                    : 0;
                const safeIdx = totalShots > 0 ? replayIdx % totalShots : 0;
                const currentShot = shots[safeIdx] ?? null;

                return (
                  <div className="min-h-0 flex-1 space-y-4 overflow-y-auto p-5 pb-20">
                    {/* OpenMontage Backlot Telemetry Strip */}
                    <div className="grid grid-cols-2 gap-3 md:grid-cols-5">
                      <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-panel)] p-3.5">
                        <div className="text-xs text-[var(--ink-muted)]">项目完成度</div>
                        <div className="font-mono-num mt-1 text-xl font-bold text-[var(--accent)]">
                          {completionPct}%
                        </div>
                        <div className="mt-2 h-1.5 overflow-hidden rounded-full bg-[var(--bg-surface)]">
                          <div
                            className="h-full rounded-full bg-[var(--accent)] transition-all"
                            style={{ width: `${completionPct}%` }}
                          />
                        </div>
                      </div>
                      <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-panel)] p-3.5">
                        <div className="text-xs text-[var(--ink-muted)]">首帧定妆进度</div>
                        <div className="font-mono-num mt-1 text-xl font-bold text-[var(--ink-primary)]">
                          {keyframeDone} / {totalShots}
                        </div>
                        <div className="mt-1 text-[11px] text-[var(--ink-muted)]">Qwen / FLUX 关键帧</div>
                      </div>
                      <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-panel)] p-3.5">
                        <div className="text-xs text-[var(--ink-muted)]">H3 视频成片</div>
                        <div className="font-mono-num mt-1 text-xl font-bold text-[var(--ok)]">
                          {videoDone} / {totalShots}
                        </div>
                        <div className="mt-1 text-[11px] text-[var(--ink-muted)]">音画同步片段</div>
                      </div>
                      <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-panel)] p-3.5">
                        <div className="text-xs text-[var(--ink-muted)]">TTS 配音轨</div>
                        <div className="font-mono-num mt-1 text-xl font-bold text-[var(--ink-primary)]">
                          {audioDone} / {totalShots}
                        </div>
                        <div className="mt-1 text-[11px] text-[var(--ink-muted)]">Qwen3-TTS 语音</div>
                      </div>
                      <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-panel)] p-3.5">
                        <div className="text-xs text-[var(--ink-muted)]">预计全片时长</div>
                        <div className="font-mono-num mt-1 text-xl font-bold text-[var(--ink-primary)]">
                          {totalSec.toFixed(1)}s
                        </div>
                        <div className="mt-1 text-[11px] text-[var(--ink-muted)]">
                          {activeProject.series ? `剧集：${activeProject.series}` : "独立单集项目"}
                        </div>
                      </div>
                    </div>

                    {/* Interactive Production Replay Stage */}
                    {currentShot && (
                      <div className="overflow-hidden rounded-2xl border border-[var(--border-strong)] bg-[var(--bg-panel)]">
                        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-hairline)] bg-[var(--bg-surface)] px-4 py-2.5">
                          <div className="flex items-center gap-2">
                            <span className="rounded-full bg-[var(--accent-soft)] px-2.5 py-0.5 text-xs font-semibold text-[var(--accent)]">
                              ▶ 生产回放 (REPLAY RUN)
                            </span>
                            <span className="text-xs font-medium text-[var(--ink-primary)]">
                              镜头 #{safeIdx + 1} · {currentShot.title}
                            </span>
                          </div>
                          <div className="flex items-center gap-1.5">
                            <button
                              type="button"
                              onClick={() => {
                                setReplayPlaying(false);
                                setReplayIdx((i) => (i - 1 + totalShots) % totalShots);
                              }}
                              aria-label="上一镜头"
                              className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-panel)] p-1.5 text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                            >
                              <SkipBack className="h-3.5 w-3.5" />
                            </button>
                            <button
                              type="button"
                              onClick={() => setReplayPlaying((p) => !p)}
                              className="btn-primary-glow inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold text-white"
                            >
                              {replayPlaying ? (
                                <>
                                  <Pause className="h-3.5 w-3.5" />
                                  暂停回放
                                </>
                              ) : (
                                <>
                                  <Play className="h-3.5 w-3.5 fill-current" />
                                  连续回放全片
                                </>
                              )}
                            </button>
                            <button
                              type="button"
                              onClick={() => {
                                setReplayPlaying(false);
                                setReplayIdx((i) => (i + 1) % totalShots);
                              }}
                              aria-label="下一镜头"
                              className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-panel)] p-1.5 text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                            >
                              <SkipForward className="h-3.5 w-3.5" />
                            </button>
                          </div>
                        </div>

                        <div className="grid grid-cols-1 gap-4 p-4 lg:grid-cols-[1fr_320px]">
                          <div className="relative flex aspect-video max-h-[380px] w-full items-center justify-center overflow-hidden rounded-xl bg-[var(--bg-stage)]">
                            {currentShot.videoUrl ? (
                              <StudioVideoPlayer
                                key={currentShot.videoUrl}
                                src={currentShot.videoUrl}
                                autoPlay={replayPlaying}
                                className="h-full w-full"
                                onCaptureFrameToEdit={(url) => wb.appendRefImage(url, { navigate: true })}
                                captureFrameLabel="抽帧送参考"
                              />
                            ) : currentShot.firstFrameUrl ? (
                              <img
                                src={resolveMediaUrl(currentShot.firstFrameUrl)}
                                alt={currentShot.title}
                                className="h-full w-full object-contain"
                              />
                            ) : (
                              <div className="text-center text-xs text-[var(--ink-muted)]">
                                <p>镜头 #{safeIdx + 1} 尚未渲染首帧或视频</p>
                              </div>
                            )}
                            {currentShot.dialogue && (
                              <div className="pointer-events-none absolute inset-x-6 bottom-4 rounded-lg bg-black/75 px-4 py-2 text-center text-sm font-medium text-white backdrop-blur-sm">
                                {currentShot.dialogue}
                              </div>
                            )}
                          </div>

                          <div className="flex flex-col justify-between gap-3 rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-3.5">
                            <div className="space-y-2">
                              <div className="flex items-center justify-between gap-2 text-xs">
                                <input
                                  type="text"
                                  value={currentShot.title}
                                  onChange={(e) => patchShot(currentShot.id, { title: e.target.value })}
                                  aria-label="编辑当前镜头标题"
                                  className="min-w-0 flex-1 bg-transparent font-semibold text-[var(--ink-primary)] outline-none focus:underline"
                                />
                                <select
                                  aria-label="当前镜头时长"
                                  value={currentShot.durationSec}
                                  onChange={(e) => patchShot(currentShot.id, { durationSec: Number(e.target.value) }, true)}
                                  className="font-mono-num rounded border border-[var(--border-hairline)] bg-[var(--bg-panel)] px-1.5 py-0.5 text-[11px]"
                                >
                                  <option value={3.0}>3.0s</option>
                                  <option value={5.2}>5.2s</option>
                                  <option value={6.6}>6.6s</option>
                                  <option value={10}>10s</option>
                                </select>
                              </div>
                              <textarea
                                rows={4}
                                value={currentShot.prompt}
                                onChange={(e) => patchShot(currentShot.id, { prompt: e.target.value })}
                                placeholder="可直接编辑当前镜头画面提示词（修改后即可按新参数重绘或重拍）…"
                                className="w-full resize-none rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-panel)] p-2 text-xs leading-relaxed text-[var(--ink-primary)] outline-none focus:border-[var(--accent)]"
                              />
                              <div className="grid grid-cols-3 gap-1.5 text-[11px]">
                                <select
                                  aria-label="当前镜头画幅"
                                  value={currentShot.aspectRatio || ""}
                                  onChange={(e) =>
                                    patchShot(currentShot.id, { aspectRatio: e.target.value || undefined }, true)
                                  }
                                  className="font-mono-num rounded border border-[var(--border-hairline)] bg-[var(--bg-panel)] px-1.5 py-1"
                                >
                                  <option value="">{activeProject.aspectRatio || "16:9"} (默认)</option>
                                  <option value="16:9">16:9</option>
                                  <option value="9:16">9:16</option>
                                  <option value="4:3">4:3</option>
                                  <option value="3:4">3:4</option>
                                  <option value="1:1">1:1</option>
                                </select>
                                <select
                                  aria-label="当前镜头视频分辨率"
                                  value={currentShot.videoResolution || ""}
                                  onChange={(e) =>
                                    patchShot(
                                      currentShot.id,
                                      {
                                        videoResolution: (e.target.value || undefined) as StoryboardShot["videoResolution"],
                                      },
                                      true
                                    )
                                  }
                                  className="font-mono-num rounded border border-[var(--border-hairline)] bg-[var(--bg-panel)] px-1.5 py-1"
                                >
                                  <option value="">{defaultVideoResolution} (默认)</option>
                                  <option value="360P">360P</option>
                                  <option value="480P">480P</option>
                                  <option value="720P">720P</option>
                                  <option value="1080P">1080P</option>
                                </select>
                                <input
                                  type="text"
                                  value={currentShot.seed || ""}
                                  onChange={(e) =>
                                    patchShot(currentShot.id, { seed: e.target.value.replace(/[^\d]/g, "") })
                                  }
                                  placeholder="Seed"
                                  className="font-mono-num rounded border border-[var(--border-hairline)] bg-[var(--bg-panel)] px-1.5 py-1"
                                />
                              </div>
                              <input
                                type="text"
                                value={currentShot.dialogue ?? ""}
                                onChange={(e) => patchShot(currentShot.id, { dialogue: e.target.value })}
                                placeholder="编辑对白/旁白…"
                                className="w-full rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-panel)] px-2 py-1 text-xs text-[var(--ink-primary)] outline-none focus:border-[var(--accent)]"
                              />
                              {currentShot.audioUrl && (
                                <audio
                                  key={currentShot.audioUrl}
                                  src={resolveMediaUrl(currentShot.audioUrl)}
                                  controls
                                  autoPlay={replayPlaying}
                                  className="mt-2 h-8 w-full"
                                />
                              )}
                            </div>

                            {/* Timeline Scrubber Pills */}
                            <div className="space-y-1.5 border-t border-[var(--border-hairline)] pt-2.5">
                              <div className="text-[11px] text-[var(--ink-muted)]">时间线镜头跳转</div>
                              <div className="flex flex-wrap gap-1.5">
                                {shots.map((sh, i) => (
                                  <button
                                    key={sh.id}
                                    type="button"
                                    onClick={() => {
                                      setReplayIdx(i);
                                      setReplayPlaying(false);
                                    }}
                                    className={`font-mono-num inline-flex items-center gap-1 rounded-md border px-2 py-1 text-xs ${
                                      i === safeIdx
                                        ? "border-[var(--accent)] bg-[var(--accent)] font-semibold text-white"
                                        : "border-[var(--border-hairline)] bg-[var(--bg-panel)] text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                                    }`}
                                  >
                                    #{i + 1}
                                    <span
                                      className={`h-1.5 w-1.5 rounded-full ${
                                        sh.videoUrl
                                          ? "bg-[var(--ok)]"
                                          : sh.firstFrameUrl
                                            ? "bg-[var(--warn)]"
                                            : "bg-[var(--ink-muted)]"
                                      }`}
                                    />
                                  </button>
                                ))}
                              </div>
                            </div>
                          </div>
                        </div>
                      </div>
                    )}

                    {/* Shot Live Status Lights Matrix */}
                    <div className="overflow-hidden rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-panel)]">
                      <div className="border-b border-[var(--border-hairline)] bg-[var(--bg-surface)] px-4 py-2.5 text-xs font-semibold text-[var(--ink-primary)]">
                        分镜生产状态灯与快捷拍片矩阵
                      </div>
                      <div className="divide-y divide-[var(--border-hairline)]">
                        {shots.map((sh, i) => {
                          const busy = shotBusyId === sh.id;
                          const anyBusy = Boolean(shotBusyId);
                          const kfSig = computeShotKeyframeSignature(activeProject, sh, defaultImageResolution);
                          const vidSig = computeShotVideoSignature(activeProject, sh, {
                            videoModel: defaultVideoModel,
                            videoResolution: defaultVideoResolution,
                          });
                          const kfUnchanged = Boolean(
                            sh.firstFrameUrl && (!sh.lastKeyframeSig || sh.lastKeyframeSig === kfSig)
                          );
                          const vidUnchanged = Boolean(
                            sh.videoUrl && (!sh.lastVideoSig || sh.lastVideoSig === vidSig)
                          );
                          return (
                            <div
                              key={sh.id}
                              className="flex flex-wrap items-center justify-between gap-3 px-4 py-3 hover:bg-[var(--bg-hover)]/40"
                            >
                              <div className="flex min-w-0 flex-1 items-center gap-3">
                                <button
                                  type="button"
                                  onClick={() => setReplayIdx(i)}
                                  className="h-12 w-20 shrink-0 overflow-hidden rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-stage)]"
                                >
                                  {sh.firstFrameUrl ? (
                                    <img
                                      src={resolveMediaUrl(sh.firstFrameUrl)}
                                      alt={sh.title}
                                      className="h-full w-full object-cover"
                                    />
                                  ) : (
                                    <span className="text-[10px] text-[var(--ink-muted)]">#{i + 1}</span>
                                  )}
                                </button>
                                <div className="min-w-0 flex-1">
                                  <div className="flex items-center gap-2">
                                    <span className="font-mono-num text-xs font-semibold text-[var(--accent)]">
                                      #{i + 1}
                                    </span>
                                    <span className="truncate text-xs font-semibold text-[var(--ink-primary)]">
                                      {sh.title}
                                    </span>
                                    <span className="font-mono-num text-[11px] text-[var(--ink-muted)]">
                                      {sh.durationSec}s
                                    </span>
                                  </div>
                                  <p className="mt-0.5 truncate text-xs text-[var(--ink-secondary)]">
                                    {sh.prompt || "尚未填写分镜提示词"}
                                  </p>
                                </div>
                              </div>

                              <div className="flex flex-wrap items-center gap-2 text-xs">
                                <span
                                  className={`rounded-full px-2 py-0.5 text-[11px] ${
                                    sh.prompt.trim()
                                      ? "bg-[var(--ok-soft)] text-[var(--ok)]"
                                      : "bg-[var(--bg-surface)] text-[var(--ink-muted)]"
                                  }`}
                                >
                                  脚本
                                </span>
                                <span
                                  className={`rounded-full px-2 py-0.5 text-[11px] ${
                                    sh.firstFrameUrl
                                      ? "bg-[var(--ok-soft)] text-[var(--ok)]"
                                      : "bg-[var(--bg-surface)] text-[var(--ink-muted)]"
                                  }`}
                                >
                                  首帧
                                </span>
                                <span
                                  className={`rounded-full px-2 py-0.5 text-[11px] ${
                                    sh.videoUrl
                                      ? "bg-[var(--ok-soft)] text-[var(--ok)]"
                                      : "bg-[var(--bg-surface)] text-[var(--ink-muted)]"
                                  }`}
                                >
                                  视频
                                </span>
                                <span
                                  className={`rounded-full px-2 py-0.5 text-[11px] ${
                                    sh.audioUrl
                                      ? "bg-[var(--ok-soft)] text-[var(--ok)]"
                                      : "bg-[var(--bg-surface)] text-[var(--ink-muted)]"
                                  }`}
                                >
                                  配音
                                </span>

                                <button
                                  type="button"
                                  disabled={anyBusy || !sh.prompt.trim()}
                                  onClick={() => void renderShotKeyframe(sh)}
                                  className={`rounded-md border px-2 py-1 text-xs disabled:opacity-40 ${
                                    kfUnchanged
                                      ? "border-amber-500/45 bg-amber-500/10 text-amber-600 dark:text-amber-300"
                                      : "border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--accent)] hover:border-[var(--accent)]"
                                  }`}
                                >
                                  {busy ? "渲染中…" : kfUnchanged ? "已出首帧" : sh.firstFrameUrl ? "新参重绘" : "出首帧"}
                                </button>
                                <button
                                  type="button"
                                  disabled={anyBusy || !sh.prompt.trim() || !videoAvailable}
                                  onClick={() => void renderShotVideo(sh)}
                                  className={`rounded-md border px-2 py-1 text-xs disabled:opacity-40 ${
                                    vidUnchanged
                                      ? "border-amber-500/45 bg-amber-500/10 text-amber-600 dark:text-amber-300"
                                      : "border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--ink-primary)] hover:border-[var(--accent)]"
                                  }`}
                                >
                                  {busy ? "渲染中…" : vidUnchanged ? "已拍视频" : sh.videoUrl ? "新参重拍" : "拍视频"}
                                </button>
                              </div>
                            </div>
                          );
                        })}
                      </div>
                    </div>
                  </div>
                );
              })()
            )
          ) : (
            /* Storyboard Shot Cards Stream */
            <div className="min-h-0 flex-1 space-y-4 overflow-y-auto p-4">
            {finalCutUrl && (
              <div className="rounded-xl border border-[var(--ok)]/40 bg-[var(--bg-panel)] p-3">
                <div className="mb-2 flex items-center justify-between text-xs">
                  <span className="font-semibold text-[var(--ok)]">全片无损拼接成片已就绪</span>
                  <a href={resolveMediaUrl(finalCutUrl)} download className="text-[var(--accent)] hover:underline">
                    下载成片
                  </a>
                </div>
                <StudioVideoPlayer
                  src={finalCutUrl}
                  className="max-h-80 w-full"
                  onCaptureFrameToEdit={(url) => wb.appendRefImage(url, { navigate: true })}
                  captureFrameLabel="抽帧送参考"
                />
              </div>
            )}

            {!activeProject ? (
              <div className="mx-auto mt-12 max-w-md rounded-xl border border-dashed border-[var(--border-strong)] p-10 text-center text-xs text-[var(--ink-secondary)]">
                <Clapperboard className="mx-auto mb-3 h-8 w-8 text-[var(--ink-muted)]" />
                <p className="font-semibold text-[var(--ink-primary)]">尚未创建分镜项目</p>
                <p className="mt-1">
                  在上方输入项目名称创建空白分镜板，或切换到「导演引导流水线」一键从模板生成多镜头脚本。
                </p>
              </div>
            ) : (
              <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
                {activeProject.shots.map((shot, idx) => {
                  const busy = shotBusyId === shot.id;
                  const anyBusy = Boolean(shotBusyId);
                  const kfSig = computeShotKeyframeSignature(activeProject, shot, defaultImageResolution);
                  const vidSig = computeShotVideoSignature(activeProject, shot, {
                    videoModel: defaultVideoModel,
                    videoResolution: defaultVideoResolution,
                  });
                  const audioSig = computeShotAudioSignature(shot);
                  const kfUnchanged = Boolean(
                    shot.firstFrameUrl && (!shot.lastKeyframeSig || shot.lastKeyframeSig === kfSig)
                  );
                  const vidUnchanged = Boolean(
                    shot.videoUrl && (!shot.lastVideoSig || shot.lastVideoSig === vidSig)
                  );
                  const audioUnchanged = Boolean(
                    shot.audioUrl && (!shot.lastAudioSig || shot.lastAudioSig === audioSig)
                  );
                  const showVideoInSlot =
                    Boolean(shot.videoUrl) && (shotPreviewMode[shot.id] ?? "video") === "video";
                  return (
                    <div
                      key={shot.id}
                      className="flex flex-col gap-3 rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-panel)] p-3.5"
                    >
                      <div className="flex items-center justify-between gap-2">
                        <div className="flex min-w-0 flex-1 items-center gap-2">
                          <span className="font-mono-num rounded bg-[var(--accent-soft)] px-1.5 py-0.5 text-[11px] font-semibold text-[var(--accent)]">
                            #{idx + 1}
                          </span>
                          <input
                            type="text"
                            value={shot.title}
                            onChange={(e) => patchShot(shot.id, { title: e.target.value })}
                            className="min-w-0 flex-1 bg-transparent text-xs font-semibold text-[var(--ink-primary)] outline-none focus:underline"
                          />
                        </div>
                        <div className="flex items-center gap-1">
                          <select
                            aria-label="镜头时长"
                            value={shot.durationSec}
                            onChange={(e) => patchShot(shot.id, { durationSec: Number(e.target.value) })}
                            className="font-mono-num rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0.5 text-[10px]"
                          >
                            <option value={3.0}>3.0s</option>
                            <option value={5.2}>5.2s</option>
                            <option value={6.6}>6.6s</option>
                            <option value={10}>10s</option>
                          </select>
                          <button
                            type="button"
                            onClick={() => moveShot(idx, -1)}
                            disabled={idx === 0}
                            className="rounded p-1 text-[var(--ink-muted)] hover:text-[var(--ink-primary)] disabled:opacity-30"
                            aria-label="上移镜头"
                          >
                            <ArrowUp className="h-3.5 w-3.5" />
                          </button>
                          <button
                            type="button"
                            onClick={() => moveShot(idx, 1)}
                            disabled={idx === activeProject.shots.length - 1}
                            className="rounded p-1 text-[var(--ink-muted)] hover:text-[var(--ink-primary)] disabled:opacity-30"
                            aria-label="下移镜头"
                          >
                            <ArrowDown className="h-3.5 w-3.5" />
                          </button>
                          <button
                            type="button"
                            onClick={() =>
                              updateProjectShots(activeProject.shots.filter((s) => s.id !== shot.id))
                            }
                            className="rounded p-1 text-[var(--ink-muted)] hover:text-[var(--danger)]"
                            aria-label="删除镜头"
                          >
                            <Trash2 className="h-3.5 w-3.5" />
                          </button>
                        </div>
                      </div>

                      <div className="grid grid-cols-1 gap-3 sm:grid-cols-[200px_1fr]">
                        {/* Visual Preview Slot (Keyframe or Rendered Video with toggle when both exist) */}
                        <div className="relative flex aspect-video items-center justify-center overflow-hidden rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-stage)]">
                          {showVideoInSlot && shot.videoUrl ? (
                            <StudioVideoPlayer
                              src={shot.videoUrl}
                              compact
                              className="h-full w-full rounded-none border-0"
                            />
                          ) : shot.firstFrameUrl ? (
                            <SmartImage
                              src={resolveThumbUrl(shot.firstFrameUrl)}
                              fallbackSrc={resolveMediaUrl(shot.firstFrameUrl)}
                              alt={shot.title}
                              className="h-full w-full object-cover"
                            />
                          ) : (
                            <span className="text-[11px] text-[var(--ink-muted)]">尚未生成首帧</span>
                          )}
                          {shot.videoUrl && shot.firstFrameUrl && (
                            <div className="absolute right-1.5 top-1.5 z-10 inline-flex rounded-md bg-black/75 p-0.5 text-[10px] backdrop-blur">
                              <button
                                type="button"
                                onClick={() => setShotPreviewMode((m) => ({ ...m, [shot.id]: "video" }))}
                                className={`rounded px-1.5 py-0.5 ${
                                  showVideoInSlot ? "bg-[var(--accent)] text-white" : "text-white/75"
                                }`}
                              >
                                视频
                              </button>
                              <button
                                type="button"
                                onClick={() => setShotPreviewMode((m) => ({ ...m, [shot.id]: "keyframe" }))}
                                className={`rounded px-1.5 py-0.5 ${
                                  !showVideoInSlot ? "bg-[var(--accent)] text-white" : "text-white/75"
                                }`}
                              >
                                首帧
                              </button>
                            </div>
                          )}
                        </div>

                        <div className="space-y-2">
                          <textarea
                            rows={3}
                            value={shot.prompt}
                            onChange={(e) => patchShot(shot.id, { prompt: e.target.value })}
                            placeholder="分镜画面、运镜与光影提示词（生成后也可随时编辑并按新参数重绘）…"
                            className="w-full resize-none rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-2 text-xs text-[var(--ink-primary)] outline-none focus:border-[var(--accent)]"
                          />
                          <div className="grid grid-cols-2 gap-1.5 text-[10px] sm:grid-cols-4">
                            <select
                              aria-label="镜头画幅"
                              value={shot.aspectRatio || ""}
                              onChange={(e) =>
                                patchShot(shot.id, { aspectRatio: e.target.value || undefined }, true)
                              }
                              className="font-mono-num rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-1 text-[var(--ink-primary)]"
                            >
                              <option value="">{activeProject.aspectRatio || "16:9"} (默认)</option>
                              <option value="16:9">16:9</option>
                              <option value="9:16">9:16</option>
                              <option value="4:3">4:3</option>
                              <option value="3:4">3:4</option>
                              <option value="1:1">1:1</option>
                            </select>
                            <select
                              aria-label="镜头首帧分辨率"
                              value={shot.imageResolution || ""}
                              onChange={(e) =>
                                patchShot(
                                  shot.id,
                                  {
                                    imageResolution: (e.target.value || undefined) as StoryboardShot["imageResolution"],
                                  },
                                  true
                                )
                              }
                              className="font-mono-num rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-1 text-[var(--ink-primary)]"
                            >
                              <option value="">{defaultImageResolution} (图默认)</option>
                              <option value="512">512</option>
                              <option value="1K">1K</option>
                              <option value="2K" disabled={!isImageTierAllowed("2K", "16:9", trialPolicy)}>
                                2K{!isImageTierAllowed("2K", "16:9", trialPolicy) ? " (试用上限)" : ""}
                              </option>
                            </select>
                            <select
                              aria-label="镜头视频分辨率"
                              value={shot.videoResolution || ""}
                              onChange={(e) =>
                                patchShot(
                                  shot.id,
                                  {
                                    videoResolution: (e.target.value || undefined) as StoryboardShot["videoResolution"],
                                  },
                                  true
                                )
                              }
                              className="font-mono-num rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-1 text-[var(--ink-primary)]"
                            >
                              <option value="">{defaultVideoResolution} (默认)</option>
                              <option value="360P">360P</option>
                              <option value="480P" disabled={!isVideoResolutionAllowed("480P", trialPolicy)}>
                                480P
                              </option>
                              <option value="720P" disabled={!isVideoResolutionAllowed("720P", trialPolicy)}>
                                720P{!isVideoResolutionAllowed("720P", trialPolicy) ? " (试用上限)" : ""}
                              </option>
                              <option value="1080P" disabled={!isVideoResolutionAllowed("1080P", trialPolicy)}>
                                1080P{!isVideoResolutionAllowed("1080P", trialPolicy) ? " (试用上限)" : ""}
                              </option>
                            </select>
                            <input
                              type="text"
                              value={shot.seed || ""}
                              onChange={(e) => patchShot(shot.id, { seed: e.target.value.replace(/[^\d]/g, "") })}
                              placeholder="Seed 随机"
                              className="font-mono-num rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-1 text-[var(--ink-primary)]"
                            />
                          </div>
                          <input
                            type="text"
                            value={shot.dialogue ?? ""}
                            onChange={(e) => patchShot(shot.id, { dialogue: e.target.value })}
                            placeholder="可选对白/旁白（点击下方合成 Qwen3-TTS 配音）"
                            className="w-full rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-1 text-xs"
                          />
                          {shot.audioUrl && (
                            <audio src={resolveMediaUrl(shot.audioUrl)} controls className="h-8 w-full" />
                          )}
                        </div>
                      </div>

                      {/* Asset Bindings */}
                      {assets.length > 0 && (
                        <div className="flex flex-wrap items-center gap-1">
                          <span className="text-[10px] text-[var(--ink-muted)]">绑定资产:</span>
                          {assets.slice(0, 8).map((a) => {
                            const bound = shot.assetIds.includes(a.id);
                            return (
                              <button
                                key={a.id}
                                type="button"
                                onClick={() =>
                                  patchShot(shot.id, {
                                    assetIds: bound
                                      ? shot.assetIds.filter((id) => id !== a.id)
                                      : [...shot.assetIds, a.id],
                                  })
                                }
                                className={`rounded-full border px-2 py-0.5 text-[10px] ${
                                  bound
                                    ? "border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]"
                                    : "border-[var(--border-hairline)] text-[var(--ink-secondary)]"
                                }`}
                              >
                                @{a.name}
                              </button>
                            );
                          })}
                        </div>
                      )}

                      {/* Inline Shot Production Actions with Duplicate-Run Protection */}
                      <div className="flex flex-wrap items-center justify-between gap-1.5 border-t border-[var(--border-hairline)] pt-2">
                        <div className="flex flex-wrap items-center gap-1.5">
                          <button
                            type="button"
                            disabled={anyBusy || !shot.prompt.trim()}
                            onClick={() => void renderShotKeyframe(shot)}
                            className={`inline-flex items-center gap-1 rounded-md px-2.5 py-1 text-[11px] font-medium disabled:opacity-40 ${
                              kfUnchanged
                                ? "border border-amber-500/45 bg-amber-500/10 text-amber-600 hover:bg-amber-500/20 dark:text-amber-300"
                                : "bg-[var(--accent-soft)] text-[var(--accent)] hover:bg-[var(--accent)] hover:text-white"
                            }`}
                          >
                            <Sparkles className="h-3 w-3" />
                            {busy
                              ? "执行中…"
                              : kfUnchanged
                                ? "已生成首帧（参数未改）"
                                : shot.firstFrameUrl
                                  ? "按新参数重绘首帧"
                                  : "生成首帧"}
                          </button>
                          <button
                            type="button"
                            disabled={anyBusy || !shot.prompt.trim() || !videoAvailable}
                            onClick={() => void renderShotVideo(shot)}
                            className={`inline-flex items-center gap-1 rounded-md border px-2.5 py-1 text-[11px] font-medium disabled:opacity-40 ${
                              vidUnchanged
                                ? "border-amber-500/45 bg-amber-500/10 text-amber-600 hover:bg-amber-500/20 dark:text-amber-300"
                                : "border-[var(--border-strong)] bg-[var(--bg-surface)] text-[var(--ink-primary)] hover:border-[var(--accent)]"
                            }`}
                          >
                            <Film className="h-3 w-3" />
                            {busy
                              ? "执行中…"
                              : vidUnchanged
                                ? "已拍视频（参数未改）"
                                : shot.videoUrl
                                  ? "按新参数重拍视频"
                                  : "拍视频 (H3)"}
                          </button>
                          <button
                            type="button"
                            disabled={anyBusy || !shot.dialogue?.trim()}
                            onClick={() => void renderShotAudio(shot)}
                            className={`inline-flex items-center gap-1 rounded-md border px-2.5 py-1 text-[11px] disabled:opacity-40 ${
                              audioUnchanged
                                ? "border-amber-500/45 bg-amber-500/10 text-amber-600 dark:text-amber-300"
                                : "border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                            }`}
                          >
                            <Mic className="h-3 w-3" />
                            {audioUnchanged ? "已配音" : "配音"}
                          </button>
                        </div>
                        {shot.firstFrameUrl && (
                          <button
                            type="button"
                            onClick={() => wb.sendToEdit(shot.firstFrameUrl!, undefined, shot.prompt)}
                            className="text-[11px] text-[var(--ink-secondary)] hover:text-[var(--accent)]"
                          >
                            进工作台精修 →
                          </button>
                        )}
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
          )}
        </div>
      ) : (
        /* OpenMontage Guided Director Pipelines */
        <div className="min-h-0 flex-1 overflow-y-auto p-4">
          <div className="mx-auto max-w-5xl space-y-5">
            <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
              {DIRECTOR_TEMPLATES.map((tpl) => {
                const active = selectedTpl.id === tpl.id;
                return (
                  <button
                    key={tpl.id}
                    type="button"
                    onClick={() => {
                      setSelectedTpl(tpl);
                      setBrief(tpl.defaultBrief);
                      setPipelineStage(1);
                    }}
                    className={`rounded-xl border p-4 text-left transition-all ${
                      active
                        ? "border-[var(--accent)] bg-[var(--accent-soft)]"
                        : "border-[var(--border-hairline)] bg-[var(--bg-panel)] hover:border-[var(--border-strong)]"
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-sm font-semibold text-[var(--ink-primary)]">{tpl.title}</span>
                      <span className="rounded bg-[var(--bg-surface)] px-2 py-0.5 text-[10px] font-medium text-[var(--accent)]">
                        {tpl.badge}
                      </span>
                    </div>
                    <p className="mt-1.5 text-xs text-[var(--ink-secondary)]">{tpl.summary}</p>
                    <div className="mt-3 flex flex-wrap items-center gap-1.5 text-[10px] text-[var(--ink-muted)]">
                      {tpl.stages.map((st, idx) => (
                        <span key={st} className="inline-flex items-center gap-1">
                          {idx > 0 && <ArrowRight className="h-2.5 w-2.5" />}
                          <span className="rounded bg-[var(--bg-surface)] px-1.5 py-0.5">{st}</span>
                        </span>
                      ))}
                    </div>
                  </button>
                );
              })}
            </div>

            {/* Stage 1 & Stage 2 Human-in-the-loop Gate */}
            <div className="space-y-4 rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-panel)] p-4">
              <div className="flex items-center justify-between">
                <h2 className="text-sm font-semibold text-[var(--ink-primary)]">
                  {pipelineStage === 1
                    ? "阶段 1 · 输入创作简报与主题方向"
                    : "阶段 2 · 人工审片卡点（可逐镜微调后再推进分镜生产）"}
                </h2>
                <span className="font-mono-num text-xs text-[var(--accent)]">Stage {pipelineStage} / 2</span>
              </div>

              {pipelineStage === 1 ? (
                <>
                  <textarea
                    rows={3}
                    value={brief}
                    onChange={(e) => setBrief(e.target.value)}
                    placeholder="描述你想要创作的主题、主角特征、氛围或短剧梗概…"
                    className="w-full rounded-lg border border-[var(--border-strong)] bg-[var(--bg-surface)] p-3 text-xs text-[var(--ink-primary)] outline-none focus:border-[var(--accent)]"
                  />
                  <div className="flex justify-end">
                    <button
                      type="button"
                      disabled={!brief.trim() || pipelineBusy}
                      onClick={() => void buildPipelineBreakdown()}
                      className="inline-flex items-center gap-1.5 rounded-lg bg-[var(--accent)] px-4 py-2 text-xs font-semibold text-white hover:bg-[var(--accent-hover)] disabled:opacity-40"
                    >
                      <Wand2 className={`h-3.5 w-3.5 ${pipelineBusy ? "animate-spin" : ""}`} />
                      {pipelineBusy ? "AI 拆解并润色分镜中…" : "AI 生成多镜头脚本并进入审片"}
                    </button>
                  </div>
                </>
              ) : (
                <div className="space-y-3">
                  {draftShots.map((s, idx) => (
                    <div
                      key={s.id}
                      className="space-y-1.5 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-3"
                    >
                      <div className="flex items-center justify-between text-xs">
                        <span className="font-semibold text-[var(--ink-primary)]">{s.title}</span>
                        <span className="font-mono-num text-[11px] text-[var(--ink-muted)]">{s.durationSec}s</span>
                      </div>
                      <textarea
                        rows={2}
                        value={s.prompt}
                        onChange={(e) =>
                          setDraftShots((prev) =>
                            prev.map((x, i) => (i === idx ? { ...x, prompt: e.target.value } : x))
                          )
                        }
                        className="w-full rounded border border-[var(--border-hairline)] bg-[var(--bg-panel)] p-2 text-xs"
                      />
                    </div>
                  ))}
                  <div className="flex items-center justify-between pt-2">
                    <button
                      type="button"
                      onClick={() => setPipelineStage(1)}
                      className="rounded-md border border-[var(--border-hairline)] px-3 py-1.5 text-xs text-[var(--ink-secondary)]"
                    >
                      返回修改简报
                    </button>
                    <button
                      type="button"
                      onClick={commitPipelineToProject}
                      className="inline-flex items-center gap-1.5 rounded-lg bg-[var(--accent)] px-4 py-2 text-xs font-semibold text-white hover:bg-[var(--accent-hover)]"
                    >
                      <CheckCircle2 className="h-3.5 w-3.5" />
                      确认脚本并导入项目分镜板开拍
                      <Play className="h-3 w-3 fill-current" />
                    </button>
                  </div>
                </div>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
