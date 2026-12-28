import { useCallback, useEffect, useRef, useState, type CSSProperties } from "react";
import {
  Camera,
  Download,
  ImagePlus,
  Maximize,
  Minimize,
  Pause,
  PictureInPicture2,
  Play,
  Repeat,
  SkipBack,
  SkipForward,
  Volume2,
  VolumeX,
} from "lucide-react";
import { api, resolveMediaUrl, resolveThumbUrl } from "../api/client";
import { formatTimecode } from "../lib/mediaMeta";
import { showToast } from "../stores/toastStore";

interface StudioVideoPlayerProps {
  src: string;
  poster?: string | null;
  width?: number;
  height?: number;
  autoPlay?: boolean;
  defaultLoop?: boolean;
  compact?: boolean;
  className?: string;
  /** Optional callback to send a captured PNG frame directly into Workbench ref / Video first frame. */
  onCaptureFrameToEdit?: (uploadedUrl: string) => void;
  captureFrameLabel?: string;
}

const PLAYBACK_RATES = [0.5, 0.75, 1, 1.25, 1.5, 2] as const;
const FRAME_STEP_SEC = 1 / 24;
const VOLUME_STORAGE_KEY = "ncnn-studio-video-volume";

function loadSavedVolume(): number {
  try {
    const raw = window.localStorage.getItem(VOLUME_STORAGE_KEY);
    const val = raw ? Number(raw) : 1;
    return Number.isFinite(val) && val >= 0 && val <= 1 ? val : 1;
  } catch {
    return 1;
  }
}

/**
 * Cinema-grade custom video player tailored to the Studio Optical Darkroom design system:
 * - Native `<input type="range">` scrub timeline & volume controls (modern-web-guidance `slider`)
 * - Frame-by-frame stepping (-1f / +1f), loop toggle, playback speed, PiP, fullscreen
 * - One-click frame capture (download PNG or send directly into Workbench reference editing)
 * - Auto-hiding frosted-glass HUD while playing; respects `prefers-reduced-motion` on autoplay.
 */
export function StudioVideoPlayer({
  src,
  poster,
  width = 1280,
  height = 720,
  autoPlay = false,
  defaultLoop = true,
  compact = false,
  className = "",
  onCaptureFrameToEdit,
  captureFrameLabel = "抽帧送编辑",
}: StudioVideoPlayerProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const hideHudTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  const [playing, setPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const [bufferedPct, setBufferedPct] = useState(0);
  const [volume, setVolume] = useState<number>(() => loadSavedVolume());
  const [muted, setMuted] = useState(false);
  const [loop, setLoop] = useState(defaultLoop);
  const [rateIdx, setRateIdx] = useState(2); // 1x
  const [isFullscreen, setIsFullscreen] = useState(false);
  const [hudVisible, setHudVisible] = useState(true);
  const [capturing, setCapturing] = useState(false);

  const resolvedSrc = resolveMediaUrl(src);
  const resolvedPoster = poster === null ? undefined : poster ? resolveMediaUrl(poster) : resolveThumbUrl(src);
  const playbackRate = PLAYBACK_RATES[rateIdx] ?? 1;
  const pipSupported = typeof document !== "undefined" && Boolean(document.pictureInPictureEnabled);

  const clearHideTimer = () => {
    if (hideHudTimerRef.current) {
      clearTimeout(hideHudTimerRef.current);
      hideHudTimerRef.current = null;
    }
  };

  const bumpHud = useCallback(() => {
    setHudVisible(true);
    clearHideTimer();
    if (videoRef.current && !videoRef.current.paused) {
      hideHudTimerRef.current = setTimeout(() => {
        setHudVisible(false);
      }, 2400);
    }
  }, []);

  useEffect(() => {
    return () => clearHideTimer();
  }, []);

  // Reset state cleanly when switching video URL
  useEffect(() => {
    setCurrentTime(0);
    setDuration(0);
    setBufferedPct(0);
    setPlaying(false);
    setHudVisible(true);
    const v = videoRef.current;
    if (!v) return;
    v.volume = volume;
    v.muted = muted;
    v.playbackRate = playbackRate;
    const prefersReduced =
      typeof window !== "undefined" && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (autoPlay && !prefersReduced) {
      void v.play().catch(() => {
        // Autoplay may be blocked by browser policy until user gesture
      });
    }
  }, [resolvedSrc, autoPlay]);

  useEffect(() => {
    const v = videoRef.current;
    if (!v) return;
    v.volume = volume;
    v.muted = muted;
    try {
      window.localStorage.setItem(VOLUME_STORAGE_KEY, String(volume));
    } catch {
      // ignore storage errors
    }
  }, [volume, muted]);

  useEffect(() => {
    if (videoRef.current) {
      videoRef.current.playbackRate = playbackRate;
    }
  }, [playbackRate]);

  useEffect(() => {
    const onFsChange = () => {
      setIsFullscreen(document.fullscreenElement === containerRef.current);
    };
    document.addEventListener("fullscreenchange", onFsChange);
    return () => document.removeEventListener("fullscreenchange", onFsChange);
  }, []);

  const togglePlay = () => {
    const v = videoRef.current;
    if (!v) return;
    if (v.paused || v.ended) {
      void v.play().catch(() => {
        // ignore play interruption
      });
    } else {
      v.pause();
    }
    bumpHud();
  };

  const stepFrame = (dir: -1 | 1) => {
    const v = videoRef.current;
    if (!v) return;
    if (!v.paused) v.pause();
    const target = Math.max(0, Math.min(duration || v.duration || 0, v.currentTime + dir * FRAME_STEP_SEC));
    v.currentTime = target;
    setCurrentTime(target);
    bumpHud();
  };

  const handleSeek = (nextSec: number) => {
    const v = videoRef.current;
    if (!v) return;
    v.currentTime = nextSec;
    setCurrentTime(nextSec);
    bumpHud();
  };

  const toggleFullscreen = async () => {
    const el = containerRef.current;
    if (!el) return;
    try {
      if (document.fullscreenElement === el) {
        await document.exitFullscreen();
      } else {
        await el.requestFullscreen();
      }
    } catch {
      // ignore fullscreen rejection
    }
  };

  const togglePiP = async () => {
    const v = videoRef.current;
    if (!v || !pipSupported) return;
    try {
      if (document.pictureInPictureElement === v) {
        await document.exitPictureInPicture();
      } else {
        await v.requestPictureInPicture();
      }
    } catch {
      // ignore PiP rejection
    }
  };

  const captureCurrentFrameBlob = async (): Promise<Blob | null> => {
    const v = videoRef.current;
    if (!v || v.videoWidth === 0 || v.videoHeight === 0) return null;
    if (!v.paused) v.pause();
    const canvas = document.createElement("canvas");
    canvas.width = v.videoWidth;
    canvas.height = v.videoHeight;
    const ctx = canvas.getContext("2d");
    if (!ctx) return null;
    ctx.drawImage(v, 0, 0, canvas.width, canvas.height);
    return new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, "image/png"));
  };

  const handleDownloadFrame = async () => {
    if (capturing) return;
    setCapturing(true);
    try {
      const blob = await captureCurrentFrameBlob();
      if (!blob) {
        showToast("当前视频帧尚未就绪", "warn");
        return;
      }
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `frame_${formatTimecode(currentTime).replace(/[:.]/g, "-")}.png`;
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
      showToast("已保存当前帧 PNG", "ok", 1800);
    } finally {
      setCapturing(false);
    }
  };

  const handleSendFrameToEdit = async () => {
    if (!onCaptureFrameToEdit || capturing) return;
    setCapturing(true);
    try {
      const blob = await captureCurrentFrameBlob();
      if (!blob) {
        showToast("当前视频帧尚未就绪", "warn");
        return;
      }
      const file = new File([blob], `video_frame_${Date.now()}.png`, { type: "image/png" });
      const uploaded = await api.uploadRefFile(file);
      onCaptureFrameToEdit(uploaded.url);
    } catch (err) {
      showToast(`抽帧上传失败：${err instanceof Error ? err.message : String(err)}`, "error");
    } finally {
      setCapturing(false);
    }
  };

  const progressPct = duration > 0 ? Math.min(100, (currentTime / duration) * 100) : 0;
  const volPct = muted ? 0 : Math.round(volume * 100);

  return (
    <div
      ref={containerRef}
      tabIndex={0}
      onMouseMove={bumpHud}
      onMouseLeave={() => {
        if (playing) {
          clearHideTimer();
          setHudVisible(false);
        }
      }}
      onKeyDown={(e) => {
        if (e.key === " " || e.key === "k") {
          e.preventDefault();
          togglePlay();
        } else if (e.key === "," || e.key === "ArrowLeft") {
          e.preventDefault();
          stepFrame(-1);
        } else if (e.key === "." || e.key === "ArrowRight") {
          e.preventDefault();
          stepFrame(1);
        } else if (e.key.toLowerCase() === "m") {
          e.preventDefault();
          setMuted((m) => !m);
        } else if (e.key.toLowerCase() === "f") {
          e.preventDefault();
          void toggleFullscreen();
        }
      }}
      className={`group relative flex items-center justify-center overflow-hidden rounded-xl border border-[var(--border-strong)] bg-black shadow-2xl outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)] ${className}`}
    >
      <video
        ref={videoRef}
        src={resolvedSrc}
        poster={resolvedPoster}
        width={width > 0 ? width : 1280}
        height={height > 0 ? height : 720}
        loop={loop}
        playsInline
        preload="metadata"
        crossOrigin="anonymous"
        onClick={togglePlay}
        onDoubleClick={() => void toggleFullscreen()}
        onPlay={() => {
          setPlaying(true);
          bumpHud();
        }}
        onPause={() => {
          setPlaying(false);
          clearHideTimer();
          setHudVisible(true);
        }}
        onEnded={() => {
          setPlaying(false);
          setHudVisible(true);
        }}
        onLoadedMetadata={(e) => {
          setDuration(e.currentTarget.duration || 0);
        }}
        onTimeUpdate={(e) => {
          const v = e.currentTarget;
          setCurrentTime(v.currentTime || 0);
          if (v.duration > 0 && v.buffered.length > 0) {
            const end = v.buffered.end(v.buffered.length - 1);
            setBufferedPct(Math.min(100, (end / v.duration) * 100));
          }
        }}
        className="block max-h-full max-w-full cursor-pointer object-contain"
      />

      {/* Center Play Overlay when Paused */}
      {!playing && (
        <button
          type="button"
          onClick={togglePlay}
          aria-label="播放视频"
          className="absolute left-1/2 top-1/2 flex h-14 w-14 -translate-x-1/2 -translate-y-1/2 items-center justify-center rounded-full border border-white/25 bg-black/55 text-white shadow-2xl backdrop-blur-md transition-transform hover:scale-105 hover:bg-[var(--accent)]"
        >
          <Play className="ml-0.5 h-6 w-6 fill-current" />
        </button>
      )}

      {/* Custom Frosted Glass Bottom HUD */}
      <div
        className={`absolute inset-x-0 bottom-0 bg-gradient-to-t from-black/85 via-black/55 to-transparent px-3 pb-2.5 pt-8 transition-opacity duration-200 ${
          hudVisible || !playing ? "opacity-100" : "pointer-events-none opacity-0"
        }`}
      >
        {/* Native Scrubbing Range Timeline with Buffered Track */}
        <div className="relative mb-1.5 flex items-center">
          <div
            aria-hidden="true"
            className="pointer-events-none absolute inset-x-0 top-1/2 h-1 -translate-y-1/2 overflow-hidden rounded-full bg-white/20"
          >
            <div className="h-full bg-white/35 transition-[width] duration-150" style={{ width: `${bufferedPct}%` }} />
          </div>
          <input
            type="range"
            aria-label="视频播放进度"
            aria-valuetext={`${formatTimecode(currentTime)} / ${formatTimecode(duration)}`}
            min={0}
            max={duration || 1}
            step={0.01}
            value={Math.min(currentTime, duration || 1)}
            onChange={(e) => handleSeek(Number(e.target.value))}
            style={{ "--slider-progress": `${progressPct}%` } as CSSProperties}
            className="studio-video-range relative z-10 w-full"
          />
        </div>

        {/* Control Buttons Row */}
        <div className="flex flex-wrap items-center justify-between gap-2 text-white">
          <div className="flex items-center gap-1">
            <button
              type="button"
              onClick={togglePlay}
              aria-label={playing ? "暂停" : "播放"}
              title={playing ? "暂停 (Space)" : "播放 (Space)"}
              className="inline-flex h-8 w-8 items-center justify-center rounded-lg hover:bg-white/15"
            >
              {playing ? <Pause className="h-4 w-4 fill-current" /> : <Play className="h-4 w-4 fill-current" />}
            </button>

            {!compact && (
              <>
                <button
                  type="button"
                  onClick={() => stepFrame(-1)}
                  aria-label="上一帧"
                  title="上一帧 (,)"
                  className="inline-flex h-8 w-8 items-center justify-center rounded-lg text-white/80 hover:bg-white/15 hover:text-white"
                >
                  <SkipBack className="h-3.5 w-3.5" />
                </button>
                <button
                  type="button"
                  onClick={() => stepFrame(1)}
                  aria-label="下一帧"
                  title="下一帧 (.)"
                  className="inline-flex h-8 w-8 items-center justify-center rounded-lg text-white/80 hover:bg-white/15 hover:text-white"
                >
                  <SkipForward className="h-3.5 w-3.5" />
                </button>
              </>
            )}

            <span className="font-mono-num ml-1 select-none text-[11px] text-white/90">
              {formatTimecode(currentTime)} <span className="text-white/50">/</span> {formatTimecode(duration)}
            </span>
          </div>

          <div className="flex items-center gap-1">
            {/* Volume Mute + Native Range Slider */}
            <div className="flex items-center gap-1">
              <button
                type="button"
                onClick={() => setMuted((m) => !m)}
                aria-label={muted || volume === 0 ? "取消静音" : "静音"}
                title="静音切换 (M)"
                className="inline-flex h-8 w-8 items-center justify-center rounded-lg text-white/85 hover:bg-white/15 hover:text-white"
              >
                {muted || volume === 0 ? <VolumeX className="h-4 w-4" /> : <Volume2 className="h-4 w-4" />}
              </button>
              {!compact && (
                <input
                  type="range"
                  aria-label="音量"
                  aria-valuetext={`${volPct}%`}
                  min={0}
                  max={1}
                  step={0.05}
                  value={muted ? 0 : volume}
                  onChange={(e) => {
                    const next = Number(e.target.value);
                    setVolume(next);
                    if (next > 0 && muted) setMuted(false);
                  }}
                  style={{ "--slider-progress": `${volPct}%` } as CSSProperties}
                  className="studio-video-range hidden w-16 sm:block"
                />
              )}
            </div>

            {/* Playback Speed Cycle */}
            <button
              type="button"
              onClick={() => setRateIdx((i) => (i + 1) % PLAYBACK_RATES.length)}
              title="切换播放倍速"
              className="font-mono-num inline-flex h-7 items-center rounded-md bg-white/10 px-1.5 text-[11px] font-medium text-white/90 hover:bg-white/20"
            >
              {playbackRate}×
            </button>

            {/* Loop Toggle */}
            <button
              type="button"
              onClick={() => setLoop((l) => !l)}
              aria-pressed={loop}
              title={loop ? "循环播放：已开启" : "循环播放：已关闭"}
              className={`inline-flex h-8 w-8 items-center justify-center rounded-lg transition-colors ${
                loop ? "bg-[var(--accent)]/85 text-white" : "text-white/70 hover:bg-white/15 hover:text-white"
              }`}
            >
              <Repeat className="h-3.5 w-3.5" />
            </button>

            {/* Frame Capture Actions */}
            {!compact && (
              <button
                type="button"
                disabled={capturing}
                onClick={() => void handleDownloadFrame()}
                title="截取当前画面保存 PNG"
                className="inline-flex h-8 w-8 items-center justify-center rounded-lg text-white/85 hover:bg-white/15 hover:text-white disabled:opacity-40"
              >
                <Camera className="h-3.5 w-3.5" />
              </button>
            )}

            {onCaptureFrameToEdit && (
              <button
                type="button"
                disabled={capturing}
                onClick={() => void handleSendFrameToEdit()}
                title={captureFrameLabel}
                className="inline-flex h-7 items-center gap-1 rounded-md bg-white/15 px-2 text-[11px] font-medium text-white hover:bg-[var(--accent)] disabled:opacity-40"
              >
                <ImagePlus className="h-3.5 w-3.5" />
                <span className="hidden sm:inline">{captureFrameLabel}</span>
              </button>
            )}

            <a
              href={resolvedSrc}
              download
              title="下载视频原文件"
              className="inline-flex h-8 w-8 items-center justify-center rounded-lg text-white/85 hover:bg-white/15 hover:text-white"
            >
              <Download className="h-3.5 w-3.5" />
            </a>

            {pipSupported && !compact && (
              <button
                type="button"
                onClick={() => void togglePiP()}
                aria-label="画中画"
                title="画中画播放"
                className="hidden h-8 w-8 items-center justify-center rounded-lg text-white/85 hover:bg-white/15 hover:text-white sm:inline-flex"
              >
                <PictureInPicture2 className="h-3.5 w-3.5" />
              </button>
            )}

            <button
              type="button"
              onClick={() => void toggleFullscreen()}
              aria-label={isFullscreen ? "退出全屏" : "全屏"}
              title="全屏 (F)"
              className="inline-flex h-8 w-8 items-center justify-center rounded-lg text-white/85 hover:bg-white/15 hover:text-white"
            >
              {isFullscreen ? <Minimize className="h-3.5 w-3.5" /> : <Maximize className="h-3.5 w-3.5" />}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
