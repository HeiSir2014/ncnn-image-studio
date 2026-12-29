import { useCallback, useEffect, useMemo } from "react";
import {
  Background,
  Controls,
  Handle,
  MiniMap,
  Position,
  ReactFlow,
  ReactFlowProvider,
  useEdgesState,
  useNodesState,
  useReactFlow,
  type Edge,
  type Node,
  type NodeProps,
} from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import { Film, LayoutGrid, Maximize2, Mic, Plus, Sparkles, User, Wand2 } from "lucide-react";
import { resolveMediaUrl } from "../api/client";
import type { ProjectRecord, StoryboardShot, StudioAssetRecord } from "../api/types";
import {
  computeShotAudioSignature,
  computeShotKeyframeSignature,
  computeShotVideoSignature,
} from "../lib/generationGuard";
import { useColorScheme } from "../lib/theme";
import { isImageTierAllowed, useTrialPolicyStore } from "../lib/trialPolicy";
import { StudioVideoPlayer } from "./StudioVideoPlayer";

interface StoryboardNodeCanvasProps {
  project: ProjectRecord;
  assets: StudioAssetRecord[];
  shotBusyId: string | null;
  videoAvailable: boolean;
  defaultImageResolution: "512" | "1K" | "2K";
  defaultVideoModel: string;
  defaultVideoResolution: "360P" | "480P" | "720P" | "1080P";
  onAddShot: () => void;
  onPatchShot: (shotId: string, partial: Partial<StoryboardShot>, immediate?: boolean) => void;
  onRenderKeyframe: (shot: StoryboardShot) => void;
  onRenderVideo: (shot: StoryboardShot) => void;
  onRenderAudio: (shot: StoryboardShot) => void;
  onEditKeyframe: (shot: StoryboardShot) => void;
}

interface AssetNodeData extends Record<string, unknown> {
  asset: StudioAssetRecord;
}

interface ShotKeyframeNodeData extends Record<string, unknown> {
  shot: StoryboardShot;
  index: number;
  busy: boolean;
  anyBusy: boolean;
  keyframeUnchanged: boolean;
  projectAspectRatio: string;
  defaultImageResolution: "512" | "1K" | "2K";
  onPatchShot: (shotId: string, partial: Partial<StoryboardShot>, immediate?: boolean) => void;
  onRenderKeyframe: (shot: StoryboardShot) => void;
  onEditKeyframe: (shot: StoryboardShot) => void;
}

interface ShotMediaNodeData extends Record<string, unknown> {
  shot: StoryboardShot;
  index: number;
  busy: boolean;
  anyBusy: boolean;
  videoAvailable: boolean;
  videoUnchanged: boolean;
  audioUnchanged: boolean;
  defaultVideoResolution: "360P" | "480P" | "720P" | "1080P";
  onPatchShot: (shotId: string, partial: Partial<StoryboardShot>, immediate?: boolean) => void;
  onRenderVideo: (shot: StoryboardShot) => void;
  onRenderAudio: (shot: StoryboardShot) => void;
}

const KIND_LABELS: Record<string, string> = {
  character: "角色",
  scene: "场景",
  prop: "道具",
  style: "风格",
};

function AssetNodeCard({ data }: NodeProps<Node<AssetNodeData>>) {
  const { asset } = data;
  return (
    <div className="w-[210px] overflow-hidden rounded-xl border border-[var(--border-strong)] bg-[var(--bg-panel)] shadow-lg">
      <div className="flex items-center justify-between border-b border-[var(--border-hairline)] bg-[var(--bg-surface)] px-3 py-1.5">
        <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-[var(--ink-primary)]">
          <User className="h-3.5 w-3.5 text-[var(--accent)]" />
          @{asset.name}
        </span>
        <span className="rounded bg-[var(--accent-soft)] px-1.5 py-0.5 text-[10px] font-medium text-[var(--accent)]">
          {KIND_LABELS[asset.kind] ?? asset.kind}
        </span>
      </div>
      <div className="flex items-center gap-2.5 p-2.5">
        <img
          src={resolveMediaUrl(asset.imageUrl)}
          alt={asset.name}
          className="h-14 w-14 shrink-0 rounded-lg border border-[var(--border-hairline)] object-cover"
        />
        <p className="line-clamp-3 text-xs text-[var(--ink-secondary)]">
          {asset.promptSnippet || asset.description || "已绑定资产锚点"}
        </p>
      </div>
      <Handle type="source" position={Position.Right} className="!h-2.5 !w-2.5 !bg-[var(--accent)]" />
    </div>
  );
}

function ShotKeyframeNodeCard({ data }: NodeProps<Node<ShotKeyframeNodeData>>) {
  const {
    shot,
    index,
    busy,
    anyBusy,
    keyframeUnchanged,
    projectAspectRatio,
    defaultImageResolution,
    onPatchShot,
    onRenderKeyframe,
    onEditKeyframe,
  } = data;
  return (
    <div className="w-[300px] overflow-hidden rounded-xl border border-[var(--border-strong)] bg-[var(--bg-panel)] shadow-xl">
      <Handle type="target" position={Position.Left} className="!h-2.5 !w-2.5 !bg-[var(--accent)]" />
      <Handle type="target" id="seq-in" position={Position.Top} className="!h-2 !w-2 !bg-[var(--ink-muted)]" />

      <div className="flex items-center justify-between gap-2 border-b border-[var(--border-hairline)] bg-[var(--bg-surface)] px-3 py-2">
        <div className="flex min-w-0 items-center gap-1.5">
          <span className="font-mono-num rounded bg-[var(--accent-soft)] px-1.5 py-0.5 text-[11px] font-semibold text-[var(--accent)]">
            #{index + 1}
          </span>
          <input
            type="text"
            value={shot.title}
            onChange={(e) => onPatchShot(shot.id, { title: e.target.value })}
            aria-label="编辑镜头标题"
            className="nodrag min-w-0 flex-1 bg-transparent text-xs font-semibold text-[var(--ink-primary)] outline-none focus:underline"
          />
        </div>
        <span className="font-mono-num shrink-0 text-[10px] text-[var(--ink-muted)]">
          {shot.aspectRatio || projectAspectRatio} · {shot.imageResolution || defaultImageResolution}
        </span>
      </div>

      <div className="space-y-2 p-2.5">
        <div className="flex aspect-video items-center justify-center overflow-hidden rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-stage)]">
          {shot.firstFrameUrl ? (
            <img
              src={resolveMediaUrl(shot.firstFrameUrl)}
              alt={shot.title}
              className="h-full w-full object-cover"
            />
          ) : (
            <span className="text-xs text-[var(--ink-muted)]">待生成首帧关键图</span>
          )}
        </div>
        <textarea
          rows={3}
          value={shot.prompt}
          onChange={(e) => onPatchShot(shot.id, { prompt: e.target.value })}
          placeholder="可直接编辑分镜提示词（改完后自动解锁重绘）…"
          className="nodrag nowheel w-full resize-none rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-1.5 text-[11px] leading-snug text-[var(--ink-primary)] outline-none focus:border-[var(--accent)]"
        />
        <div className="grid grid-cols-3 gap-1 text-[10px]">
          <select
            aria-label="首帧画幅"
            value={shot.aspectRatio || ""}
            onChange={(e) => onPatchShot(shot.id, { aspectRatio: e.target.value || undefined }, true)}
            className="nodrag font-mono-num rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-1 text-[var(--ink-primary)]"
          >
            <option value="">画幅({projectAspectRatio})</option>
            <option value="16:9">16:9</option>
            <option value="9:16">9:16</option>
            <option value="4:3">4:3</option>
            <option value="3:4">3:4</option>
            <option value="1:1">1:1</option>
          </select>
          <select
            aria-label="首帧分辨率"
            value={shot.imageResolution || ""}
            onChange={(e) =>
              onPatchShot(
                shot.id,
                { imageResolution: (e.target.value || undefined) as StoryboardShot["imageResolution"] },
                true
              )
            }
            className="nodrag font-mono-num rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-1 text-[var(--ink-primary)]"
          >
            <option value="">清晰({defaultImageResolution})</option>
            <option value="512">512</option>
            <option value="1K">1K</option>
            <option
              value="2K"
              disabled={!isImageTierAllowed("2K", "16:9", useTrialPolicyStore.getState().policy)}
            >
              2K
            </option>
          </select>
          <input
            type="text"
            value={shot.seed || ""}
            onChange={(e) => onPatchShot(shot.id, { seed: e.target.value.replace(/[^\d]/g, "") })}
            placeholder="Seed 随机"
            className="nodrag font-mono-num rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-1 text-[var(--ink-primary)]"
          />
        </div>
        <div className="flex items-center gap-1.5 pt-1">
          <button
            type="button"
            disabled={anyBusy || !shot.prompt.trim()}
            onClick={() => onRenderKeyframe(shot)}
            className={`nodrag inline-flex flex-1 items-center justify-center gap-1 rounded-md px-2 py-1 text-xs font-medium disabled:opacity-40 ${
              keyframeUnchanged
                ? "border border-amber-500/45 bg-amber-500/10 text-amber-600 hover:bg-amber-500/20 dark:text-amber-300"
                : "bg-[var(--accent-soft)] text-[var(--accent)] hover:bg-[var(--accent)] hover:text-white"
            }`}
          >
            <Sparkles className="h-3.5 w-3.5" />
            {busy ? "渲染中…" : keyframeUnchanged ? "已生成（参数未改）" : shot.firstFrameUrl ? "按新参数重绘" : "生成首帧"}
          </button>
          {shot.firstFrameUrl && (
            <button
              type="button"
              onClick={() => onEditKeyframe(shot)}
              className="nodrag inline-flex items-center gap-1 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-1 text-xs text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
            >
              <Wand2 className="h-3 w-3" />
              精修
            </button>
          )}
        </div>
      </div>

      <Handle type="source" position={Position.Right} className="!h-2.5 !w-2.5 !bg-[var(--ok)]" />
      <Handle type="source" id="seq-out" position={Position.Bottom} className="!h-2 !w-2 !bg-[var(--ink-muted)]" />
    </div>
  );
}

function ShotMediaNodeCard({ data }: NodeProps<Node<ShotMediaNodeData>>) {
  const {
    shot,
    index,
    busy,
    anyBusy,
    videoAvailable,
    videoUnchanged,
    audioUnchanged,
    defaultVideoResolution,
    onPatchShot,
    onRenderVideo,
    onRenderAudio,
  } = data;
  return (
    <div className="w-[290px] overflow-hidden rounded-xl border border-[var(--border-strong)] bg-[var(--bg-panel)] shadow-xl">
      <Handle type="target" position={Position.Left} className="!h-2.5 !w-2.5 !bg-[var(--ok)]" />
      <div className="flex items-center justify-between border-b border-[var(--border-hairline)] bg-[var(--bg-surface)] px-3 py-2">
        <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-[var(--ink-primary)]">
          <Film className="h-3.5 w-3.5 text-[var(--ok)]" />
          镜头 #{index + 1} 音画成片
        </span>
        <span
          className={`rounded-full px-2 py-0.5 text-[10px] font-medium ${
            shot.videoUrl
              ? "bg-[var(--ok-soft)] text-[var(--ok)]"
              : "bg-[var(--bg-elevated)] text-[var(--ink-muted)]"
          }`}
        >
          {shot.videoUrl ? "已拍视频" : "待拍摄"}
        </span>
      </div>

      <div className="space-y-2 p-2.5">
        {shot.videoUrl ? (
          <div className="nodrag overflow-hidden rounded-lg">
            <StudioVideoPlayer src={shot.videoUrl} compact className="aspect-video w-full rounded-lg border-0" />
          </div>
        ) : (
          <div className="flex aspect-video items-center justify-center rounded-lg border border-dashed border-[var(--border-hairline)] bg-[var(--bg-stage)] text-xs text-[var(--ink-muted)]">
            H3 音画视频槽位
          </div>
        )}

        <div className="grid grid-cols-2 gap-1 text-[10px]">
          <select
            aria-label="视频输出分辨率"
            value={shot.videoResolution || ""}
            onChange={(e) =>
              onPatchShot(
                shot.id,
                { videoResolution: (e.target.value || undefined) as StoryboardShot["videoResolution"] },
                true
              )
            }
            className="nodrag font-mono-num rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-1 text-[var(--ink-primary)]"
          >
            <option value="">视频({defaultVideoResolution})</option>
            <option value="360P">360P</option>
            <option value="480P">480P</option>
            <option value="720P">720P</option>
            <option value="1080P">1080P</option>
          </select>
          <select
            aria-label="镜头时长"
            value={shot.durationSec}
            onChange={(e) => onPatchShot(shot.id, { durationSec: Number(e.target.value) }, true)}
            className="nodrag font-mono-num rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-1 text-[var(--ink-primary)]"
          >
            <option value={3.0}>3.0s</option>
            <option value={5.2}>5.2s</option>
            <option value={6.6}>6.6s</option>
            <option value={10}>10s</option>
          </select>
        </div>

        <input
          type="text"
          value={shot.dialogue ?? ""}
          onChange={(e) => onPatchShot(shot.id, { dialogue: e.target.value })}
          placeholder="可编辑对白/旁白（点击配音合成）"
          className="nodrag w-full rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-1 text-[11px] text-[var(--ink-primary)] outline-none focus:border-[var(--accent)]"
        />

        {shot.audioUrl && (
          <audio src={resolveMediaUrl(shot.audioUrl)} controls className="nodrag h-8 w-full" />
        )}

        <div className="flex items-center gap-1.5 pt-1">
          <button
            type="button"
            disabled={anyBusy || !shot.prompt.trim() || !videoAvailable}
            onClick={() => onRenderVideo(shot)}
            className={`nodrag inline-flex flex-1 items-center justify-center gap-1 rounded-md border px-2 py-1 text-xs font-medium disabled:opacity-40 ${
              videoUnchanged
                ? "border-amber-500/45 bg-amber-500/10 text-amber-600 hover:bg-amber-500/20 dark:text-amber-300"
                : "border-[var(--border-strong)] bg-[var(--bg-surface)] text-[var(--ink-primary)] hover:border-[var(--accent)]"
            }`}
          >
            <Film className="h-3.5 w-3.5" />
            {busy ? "渲染中…" : videoUnchanged ? "已拍（参数未改）" : shot.videoUrl ? "按新参数重拍" : "拍视频 (H3)"}
          </button>
          <button
            type="button"
            disabled={anyBusy || !shot.dialogue?.trim()}
            onClick={() => onRenderAudio(shot)}
            className={`nodrag inline-flex items-center justify-center gap-1 rounded-md border px-2 py-1 text-xs disabled:opacity-40 ${
              audioUnchanged
                ? "border-amber-500/45 bg-amber-500/10 text-amber-600 dark:text-amber-300"
                : "border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
            }`}
          >
            <Mic className="h-3.5 w-3.5" />
            {audioUnchanged ? "已配" : "配音"}
          </button>
        </div>
      </div>
    </div>
  );
}

const NODE_TYPES = {
  assetNode: AssetNodeCard,
  shotKeyframe: ShotKeyframeNodeCard,
  shotMedia: ShotMediaNodeCard,
};

function buildGraph(props: StoryboardNodeCanvasProps): { nodes: Node[]; edges: Edge[] } {
  const {
    project,
    assets,
    shotBusyId,
    videoAvailable,
    defaultImageResolution,
    defaultVideoModel,
    defaultVideoResolution,
    onPatchShot,
    onRenderKeyframe,
    onRenderVideo,
    onRenderAudio,
    onEditKeyframe,
  } = props;
  const nodes: Node[] = [];
  const edges: Edge[] = [];

  const referencedAssetIds = new Set<string>();
  for (const s of project.shots) {
    for (const aid of s.assetIds) referencedAssetIds.add(aid);
  }
  const boundAssets = assets.filter((a) => referencedAssetIds.has(a.id));

  boundAssets.forEach((asset, idx) => {
    nodes.push({
      id: `asset-${asset.id}`,
      type: "assetNode",
      position: { x: 30, y: 40 + idx * 145 },
      data: { asset },
    });
  });

  const shotX = boundAssets.length > 0 ? 310 : 60;
  const mediaX = shotX + 380;
  const rowGap = 400;
  const anyBusy = Boolean(shotBusyId);

  project.shots.forEach((shot, idx) => {
    const y = 30 + idx * rowGap;
    const kfId = `shot-kf-${shot.id}`;
    const mediaId = `shot-media-${shot.id}`;
    const busy = shotBusyId === shot.id;
    const kfSig = computeShotKeyframeSignature(project, shot, defaultImageResolution);
    const vidSig = computeShotVideoSignature(project, shot, {
      videoModel: defaultVideoModel,
      videoResolution: defaultVideoResolution,
    });
    const audioSig = computeShotAudioSignature(shot);
    const keyframeUnchanged = Boolean(shot.firstFrameUrl && (!shot.lastKeyframeSig || shot.lastKeyframeSig === kfSig));
    const videoUnchanged = Boolean(shot.videoUrl && (!shot.lastVideoSig || shot.lastVideoSig === vidSig));
    const audioUnchanged = Boolean(shot.audioUrl && (!shot.lastAudioSig || shot.lastAudioSig === audioSig));

    nodes.push({
      id: kfId,
      type: "shotKeyframe",
      position: { x: shotX, y },
      data: {
        shot,
        index: idx,
        busy,
        anyBusy,
        keyframeUnchanged,
        projectAspectRatio: project.aspectRatio || "16:9",
        defaultImageResolution,
        onPatchShot,
        onRenderKeyframe,
        onEditKeyframe,
      },
    });

    nodes.push({
      id: mediaId,
      type: "shotMedia",
      position: { x: mediaX, y },
      data: {
        shot,
        index: idx,
        busy,
        anyBusy,
        videoAvailable,
        videoUnchanged,
        audioUnchanged,
        defaultVideoResolution,
        onPatchShot,
        onRenderVideo,
        onRenderAudio,
      },
    });

    edges.push({
      id: `e-${kfId}-${mediaId}`,
      source: kfId,
      target: mediaId,
      animated: busy || Boolean(shot.firstFrameUrl && !shot.videoUrl),
      style: {
        stroke: shot.videoUrl ? "var(--ok)" : "var(--accent)",
        strokeWidth: 2,
      },
    });

    if (idx > 0) {
      const prevKfId = `shot-kf-${project.shots[idx - 1].id}`;
      edges.push({
        id: `seq-${prevKfId}-${kfId}`,
        source: prevKfId,
        sourceHandle: "seq-out",
        target: kfId,
        targetHandle: "seq-in",
        style: {
          stroke: "var(--border-strong)",
          strokeWidth: 1.5,
          strokeDasharray: "4 4",
        },
      });
    }

    for (const aid of shot.assetIds) {
      if (boundAssets.some((a) => a.id === aid)) {
        edges.push({
          id: `bind-${aid}-${shot.id}`,
          source: `asset-${aid}`,
          target: kfId,
          style: {
            stroke: "var(--accent)",
            strokeWidth: 1.5,
            strokeDasharray: "5 3",
          },
        });
      }
    }
  });

  return { nodes, edges };
}

function InnerFlowCanvas(props: StoryboardNodeCanvasProps) {
  const { fitView } = useReactFlow();
  const { resolved } = useColorScheme();
  const computed = useMemo(() => buildGraph(props), [props]);
  const [nodes, setNodes, onNodesChange] = useNodesState(computed.nodes);
  const [edges, setEdges, onEdgesChange] = useEdgesState(computed.edges);

  useEffect(() => {
    setNodes((prev) => {
      const posMap = new Map(prev.map((n) => [n.id, n.position]));
      return computed.nodes.map((n) => ({
        ...n,
        position: posMap.get(n.id) ?? n.position,
      }));
    });
    setEdges(computed.edges);
  }, [computed, setNodes, setEdges]);

  const autoArrange = useCallback(() => {
    setNodes(computed.nodes);
    setTimeout(() => {
      void fitView({ padding: 0.18, duration: 280 });
    }, 30);
  }, [computed.nodes, setNodes, fitView]);

  return (
    <div className="relative h-full w-full bg-[var(--bg-stage)]">
      {/* Floating Canvas Action Strip (Toonflow arrangeCanvas pattern) */}
      <div className="absolute right-4 top-3 z-10 flex items-center gap-1.5 rounded-xl border border-[var(--border-strong)] bg-[var(--bg-panel)]/95 p-1.5 shadow-xl backdrop-blur">
        <button
          type="button"
          onClick={props.onAddShot}
          className="inline-flex items-center gap-1 rounded-lg bg-[var(--accent)] px-2.5 py-1.5 text-xs font-semibold text-white hover:bg-[var(--accent-hover)]"
        >
          <Plus className="h-3.5 w-3.5" />
          新增镜头
        </button>
        <button
          type="button"
          onClick={autoArrange}
          className="inline-flex items-center gap-1 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-1.5 text-xs font-medium text-[var(--ink-primary)] hover:border-[var(--accent)]"
        >
          <LayoutGrid className="h-3.5 w-3.5" />
          自动整齐排布
        </button>
        <button
          type="button"
          onClick={() => void fitView({ padding: 0.18, duration: 260 })}
          className="inline-flex items-center gap-1 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-1.5 text-xs text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
        >
          <Maximize2 className="h-3.5 w-3.5" />
          适配全图
        </button>
      </div>

      <ReactFlow
        nodes={nodes}
        edges={edges}
        onNodesChange={onNodesChange}
        onEdgesChange={onEdgesChange}
        nodeTypes={NODE_TYPES}
        className={resolved === "dark" ? "dark" : "light"}
        fitView
        fitViewOptions={{ padding: 0.18 }}
        proOptions={{ hideAttribution: true }}
        minZoom={0.25}
        maxZoom={1.6}
      >
        <Background gap={22} size={1.2} color="rgba(148, 163, 184, 0.22)" />
        <Controls className="!border-[var(--border-strong)] !bg-[var(--bg-panel)] !text-[var(--ink-primary)]" />
        <MiniMap
          pannable
          zoomable
          nodeColor={(n) =>
            n.type === "assetNode" ? "#6366f1" : n.type === "shotMedia" ? "#10b981" : "#94a3b8"
          }
          maskColor="rgba(99, 102, 241, 0.12)"
          className="hidden sm:block !rounded-lg !border !border-[var(--border-strong)] !bg-[var(--bg-panel)]"
        />
      </ReactFlow>
    </div>
  );
}

export function StoryboardNodeCanvas(props: StoryboardNodeCanvasProps) {
  return (
    <ReactFlowProvider>
      <InnerFlowCanvas {...props} />
    </ReactFlowProvider>
  );
}
