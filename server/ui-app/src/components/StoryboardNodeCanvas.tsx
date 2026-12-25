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
import { useColorScheme } from "../lib/theme";

interface StoryboardNodeCanvasProps {
  project: ProjectRecord;
  assets: StudioAssetRecord[];
  shotBusyId: string | null;
  videoAvailable: boolean;
  onAddShot: () => void;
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
  onRenderKeyframe: (shot: StoryboardShot) => void;
  onEditKeyframe: (shot: StoryboardShot) => void;
}

interface ShotMediaNodeData extends Record<string, unknown> {
  shot: StoryboardShot;
  index: number;
  busy: boolean;
  videoAvailable: boolean;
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
  const { shot, index, busy, onRenderKeyframe, onEditKeyframe } = data;
  return (
    <div className="w-[280px] overflow-hidden rounded-xl border border-[var(--border-strong)] bg-[var(--bg-panel)] shadow-xl">
      <Handle type="target" position={Position.Left} className="!h-2.5 !w-2.5 !bg-[var(--accent)]" />
      <Handle type="target" id="seq-in" position={Position.Top} className="!h-2 !w-2 !bg-[var(--ink-muted)]" />

      <div className="flex items-center justify-between gap-2 border-b border-[var(--border-hairline)] bg-[var(--bg-surface)] px-3 py-2">
        <div className="flex min-w-0 items-center gap-1.5">
          <span className="font-mono-num rounded bg-[var(--accent-soft)] px-1.5 py-0.5 text-[11px] font-semibold text-[var(--accent)]">
            #{index + 1}
          </span>
          <span className="truncate text-xs font-semibold text-[var(--ink-primary)]">{shot.title}</span>
        </div>
        <span className="font-mono-num shrink-0 text-[11px] text-[var(--ink-muted)]">{shot.durationSec}s</span>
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
        <p className="line-clamp-2 text-xs text-[var(--ink-secondary)]">
          {shot.prompt || "尚未填写分镜提示词"}
        </p>
        <div className="flex items-center gap-1.5 pt-1">
          <button
            type="button"
            disabled={busy || !shot.prompt.trim()}
            onClick={() => onRenderKeyframe(shot)}
            className="nodrag inline-flex flex-1 items-center justify-center gap-1 rounded-md bg-[var(--accent-soft)] px-2 py-1 text-xs font-medium text-[var(--accent)] hover:bg-[var(--accent)] hover:text-white disabled:opacity-40"
          >
            <Sparkles className="h-3.5 w-3.5" />
            {busy ? "渲染中…" : shot.firstFrameUrl ? "重绘首帧" : "生成首帧"}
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
  const { shot, index, busy, videoAvailable, onRenderVideo, onRenderAudio } = data;
  return (
    <div className="w-[260px] overflow-hidden rounded-xl border border-[var(--border-strong)] bg-[var(--bg-panel)] shadow-xl">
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
          <video
            src={resolveMediaUrl(shot.videoUrl)}
            controls
            className="nodrag aspect-video w-full rounded-lg bg-black object-contain"
          />
        ) : (
          <div className="flex aspect-video items-center justify-center rounded-lg border border-dashed border-[var(--border-hairline)] bg-[var(--bg-stage)] text-xs text-[var(--ink-muted)]">
            H3 音画视频槽位
          </div>
        )}

        {shot.dialogue && (
          <div className="rounded-md bg-[var(--bg-surface)] px-2 py-1 text-[11px] text-[var(--ink-secondary)]">
            「{shot.dialogue}」
          </div>
        )}
        {shot.audioUrl && (
          <audio src={resolveMediaUrl(shot.audioUrl)} controls className="nodrag h-8 w-full" />
        )}

        <div className="flex items-center gap-1.5 pt-1">
          <button
            type="button"
            disabled={busy || !shot.prompt.trim() || !videoAvailable}
            onClick={() => onRenderVideo(shot)}
            className="nodrag inline-flex flex-1 items-center justify-center gap-1 rounded-md border border-[var(--border-strong)] bg-[var(--bg-surface)] px-2 py-1 text-xs font-medium text-[var(--ink-primary)] hover:border-[var(--accent)] disabled:opacity-40"
          >
            <Film className="h-3.5 w-3.5" />
            拍视频 (H3)
          </button>
          <button
            type="button"
            disabled={busy || !shot.dialogue?.trim()}
            onClick={() => onRenderAudio(shot)}
            className="nodrag inline-flex items-center justify-center gap-1 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-1 text-xs text-[var(--ink-secondary)] hover:text-[var(--ink-primary)] disabled:opacity-40"
          >
            <Mic className="h-3.5 w-3.5" />
            配音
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
  const { project, assets, shotBusyId, videoAvailable, onRenderKeyframe, onRenderVideo, onRenderAudio, onEditKeyframe } = props;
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
  const mediaX = shotX + 360;
  const rowGap = 310;

  project.shots.forEach((shot, idx) => {
    const y = 30 + idx * rowGap;
    const kfId = `shot-kf-${shot.id}`;
    const mediaId = `shot-media-${shot.id}`;
    const busy = shotBusyId === shot.id;

    nodes.push({
      id: kfId,
      type: "shotKeyframe",
      position: { x: shotX, y },
      data: {
        shot,
        index: idx,
        busy,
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
        videoAvailable,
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
          style={{ marginBottom: 56 }}
          className="!rounded-lg !border !border-[var(--border-strong)] !bg-[var(--bg-panel)]"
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
