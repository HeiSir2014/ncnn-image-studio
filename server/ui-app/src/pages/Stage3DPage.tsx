import { useEffect, useState } from "react";
import { Box, Camera, Check, Copy, ExternalLink, Sparkles, SunMedium } from "lucide-react";
import { api } from "../api/client";
import { copyText } from "../lib/clipboard";
import { showToast } from "../stores/toastStore";
import { useWorkbenchStore } from "../stores/workbenchStore";

interface Stage3DPageProps {
  theme: "dark" | "light";
}

interface LightingPreset {
  id: string;
  label: string;
  swatch: string;
  prompt: string;
}

const LIGHTING_PRESETS: LightingPreset[] = [
  {
    id: "daylight",
    label: "日戏自然光",
    swatch: "#e2e8f0",
    prompt: "严格保留 <image1> 3D 白模的空间几何、家具摆放与机位透视，转化为真实清透的清晨窗边自然散射日光，哑光真实材质与柔和室内阴影",
  },
  {
    id: "golden",
    label: "黄昏黄金逆光",
    swatch: "#f59e0b",
    prompt: "严格保留 <image1> 3D 白模的构图与建筑透视，转化为黄昏日落金色侧逆光，温暖斜射长影，空气丁达尔光线与电影胶片色彩",
  },
  {
    id: "cyber-rain",
    label: "赛博霓虹雨夜",
    swatch: "#6366f1",
    prompt: "严格保留 <image1> 3D 白模的空间结构与镜头角度，转化为赛博雨夜湿润反光地面，青蓝与洋红霓虹光晕反射，高动态电影夜戏氛围",
  },
  {
    id: "jiangnan-rain",
    label: "江南阴雨冷调",
    swatch: "#14b8a6",
    prompt: "严格保留 <image1> 3D 白模的透视与结构关系，转化为江南细雨阴天柔和冷调散射光，青石潮湿微反光，电影实拍质感",
  },
];

const CAMERA_CHIPS = [
  "35mm 电影平视中景",
  "24mm 广角空间建立镜头",
  "50mm 电影近景浅景深",
  "低机位仰拍戏剧张力",
];

export function Stage3DPage({ theme }: Stage3DPageProps) {
  const wb = useWorkbenchStore();
  const [selectedLight, setSelectedLight] = useState<LightingPreset>(LIGHTING_PRESETS[0]);
  const [selectedCam, setSelectedCam] = useState<string>(CAMERA_CHIPS[0]);
  const [copied, setCopied] = useState(false);

  const combinedPrompt = `${selectedLight.prompt}，${selectedCam}，如附带 <image2> 人物锚点则保持人物面容、服饰与道具一致，严格真实光影融合。`;
  const iframeSrc = `/3dbox?embed=1&theme=${encodeURIComponent(theme)}`;

  // Bridge direct exports from embedded /3dbox into Studio v2 Workbench (Legacy parity!)
  useEffect(() => {
    const onMsg = (ev: MessageEvent) => {
      if (ev.origin !== window.location.origin) return;
      const data = ev.data as { type?: string; mode?: "control" | "ref"; dataUrl?: string; suggestedPrompt?: string } | null;
      if (!data || data.type !== "studio:3dbox-export" || !data.dataUrl) return;
      void (async () => {
        try {
          const blob = await (await fetch(data.dataUrl!)).blob();
          const name = data.mode === "control" ? `3dbox-depth-${Date.now()}.png` : `3dbox-stage-${Date.now()}.png`;
          const uploaded = await api.uploadRefFile(new File([blob], name, { type: "image/png" }));
          if (data.mode === "control") {
            wb.patch({
              controlImageUrl: uploaded.url,
              prompt: wb.prompt.trim() ? wb.prompt : data.suggestedPrompt || combinedPrompt,
            });
            wb.setRoute("workbench");
            showToast("已导入 3D 深度/结构引导图到工作台", "ok");
          } else {
            wb.addRefImage({ id: crypto.randomUUID(), url: uploaded.url, name });
            wb.patch({
              prompt: wb.prompt.trim() ? wb.prompt : data.suggestedPrompt || combinedPrompt,
              model: "qwen-image-2.1-turbo",
            });
            wb.setRoute("workbench");
            showToast("已导入 3D 白模截图到参考图槽位", "ok");
          }
        } catch {
          // ignore export upload failure
        }
      })();
    };
    window.addEventListener("message", onMsg);
    return () => window.removeEventListener("message", onMsg);
  }, [wb, combinedPrompt]);

  const handleCopyPrompt = () => {
    void copyText(combinedPrompt).then((ok) => {
      if (!ok) {
        showToast("复制失败，请手动选中复制", "warn", 1800);
        return;
      }
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    });
  };

  const handleSendToWorkbench = () => {
    wb.patch({
      prompt: combinedPrompt,
      model: "qwen-image-2.1-turbo",
    });
    wb.setRoute("workbench");
    showToast("已携带 3D 打光提示词进入工作台", "ok");
  };

  return (
    <div className="flex min-h-0 flex-1 flex-col overflow-hidden bg-[var(--bg-canvas)]">
      {/* Toonflow TrumanMap-inspired Native Darkroom Control Shell */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--border-hairline)] bg-[var(--bg-panel)] px-4 py-2.5">
        <div className="flex flex-wrap items-center gap-3">
          <div className="flex items-center gap-2">
            <Box className="h-4 w-4 text-[var(--accent)]" />
            <span className="text-sm font-semibold text-[var(--ink-primary)]">3D 白模导演舞台</span>
          </div>

          <div className="flex flex-wrap items-center gap-1.5">
            <span className="inline-flex items-center gap-1 text-xs text-[var(--ink-muted)]">
              <SunMedium className="h-3.5 w-3.5" />
              打光预设:
            </span>
            {LIGHTING_PRESETS.map((p) => (
              <button
                key={p.id}
                type="button"
                onClick={() => setSelectedLight(p)}
                className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-xs font-medium transition-colors ${
                  selectedLight.id === p.id
                    ? "border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]"
                    : "border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                }`}
              >
                <span className="h-2.5 w-2.5 rounded-full" style={{ backgroundColor: p.swatch }} />
                {p.label}
              </button>
            ))}
          </div>

          <div className="hidden items-center gap-1 xl:flex">
            <Camera className="h-3.5 w-3.5 text-[var(--ink-muted)]" />
            {CAMERA_CHIPS.map((chip) => (
              <button
                key={chip}
                type="button"
                onClick={() => setSelectedCam(chip)}
                className={`rounded-md border px-2 py-1 text-xs transition-colors ${
                  selectedCam === chip
                    ? "border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]"
                    : "border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--ink-secondary)]"
                }`}
              >
                {chip}
              </button>
            ))}
          </div>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={handleCopyPrompt}
            className="inline-flex items-center gap-1 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-1.5 text-xs text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
          >
            {copied ? <Check className="h-3.5 w-3.5 text-[var(--ok)]" /> : <Copy className="h-3.5 w-3.5" />}
            {copied ? "已复制光影词" : "复制白模光影词"}
          </button>
          <button
            type="button"
            onClick={handleSendToWorkbench}
            className="btn-primary-glow inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold text-white"
          >
            <Sparkles className="h-3.5 w-3.5" />
            带打光词去工作台融合
          </button>
          <a
            href="/3dbox"
            target="_blank"
            rel="noreferrer"
            className="inline-flex items-center gap-1 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-1.5 text-xs text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
          >
            <ExternalLink className="h-3.5 w-3.5" />
            独立全屏
          </a>
        </div>
      </div>

      {/* 3-Step Anchoring Workflow Hint Strip */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-hairline)] bg-[var(--bg-surface)]/70 px-4 py-1.5 text-xs text-[var(--ink-secondary)]">
        <span className="truncate">
          <strong className="text-[var(--ink-primary)]">白模防穿帮管线：</strong>
          1. 在下方 3D 舞台摆好机位与道具并导出白模截图 → 2. 点击右侧「带打光词去工作台融合」并拖入白模图 + 人物锚点 → 3. 出首帧后直通 H3 视频。
        </span>
      </div>

      <iframe
        src={iframeSrc}
        title="3D 白模导演舞台 (Three.js WebGL)"
        className="min-h-0 flex-1 w-full border-0 bg-[var(--bg-canvas)]"
      />
    </div>
  );
}
