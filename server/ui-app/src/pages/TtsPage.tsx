import { useEffect, useMemo, useRef, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { AudioLines, Copy, Download, Mic, Plus, Sparkles, Square, Trash2, Upload, Volume2 } from "lucide-react";
import { api, resolveMediaUrl } from "../api/client";
import type { HistoryRecord } from "../api/types";
import { copyText } from "../lib/clipboard";
import { showToast } from "../stores/toastStore";

const TELEPROMPTER_SCRIPTS = [
  { label: "日常对话", text: "大家好，我是一个热爱科技的人。今天天气真不错，我们一起去公园散步吧，顺便聊聊最近的新鲜事。" },
  { label: "新闻播报", text: "在这个充满机遇的时代，人工智能正以前所未有的速度改变着我们的生活方式和工作模式。" },
  { label: "情感表达", text: "说实话，当我第一次看到这个结果的时候，真的特别开心，忍不住想和所有人分享这份喜悦。" },
  { label: "技术介绍", text: "语音合成技术通过深度学习模型，将文本转换为自然流畅的语音，广泛应用于智能助手和有声读物等领域。" },
  { label: "故事叙述", text: "从前有一座山，山里有一座庙，庙里住着一位老和尚。有一天，老和尚对小和尚说：我给你讲个故事吧。" },
  { label: "English", text: "Hi there! The weather looks amazing today. Shall we take a walk in the park and catch up on what has been happening?" },
];

interface TtsPageProps {
  recentHistory: HistoryRecord[];
}

export function TtsPage({ recentHistory }: TtsPageProps) {
  const qc = useQueryClient();
  const refAudioInputRef = useRef<HTMLInputElement>(null);

  const [mode, setMode] = useState<"speech" | "design" | "clone">("speech");
  const [text, setText] = useState("江南的雨，总是落得这样轻。");
  const [voice, setVoice] = useState("vivian");
  const [modelSize, setModelSize] = useState<"0.6b" | "1.7b">("1.7b");
  const [language, setLanguage] = useState("zh");
  const [format, setFormat] = useState<"opus" | "wav" | "mp3">("opus");
  const [instruct, setInstruct] = useState("温柔清澈的年轻女声，语速舒缓带轻微微笑感");

  // Voice Clone / Extract Embedding state
  const [cloneVoiceId, setCloneVoiceId] = useState("");
  const [cloneName, setCloneName] = useState("");
  const [refAudioUrl, setRefAudioUrl] = useState("");
  const [refText, setRefText] = useState(TELEPROMPTER_SCRIPTS[0].text);
  const [mobileVoicesOpen, setMobileVoicesOpen] = useState(false);

  // Live Browser Mic Recorder + Teleprompter state (Legacy parity!)
  const [recording, setRecording] = useState(false);
  const [recSeconds, setRecSeconds] = useState(0);
  const [recPreviewUrl, setRecPreviewUrl] = useState<string | null>(null);
  const [recUploading, setRecUploading] = useState(false);
  const mediaRecRef = useRef<MediaRecorder | null>(null);
  const recChunksRef = useRef<Blob[]>([]);
  const recTimerRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (recTimerRef.current) window.clearInterval(recTimerRef.current);
      if (mediaRecRef.current && mediaRecRef.current.state !== "inactive") {
        mediaRecRef.current.stop();
      }
    };
  }, []);

  const toggleRecording = async () => {
    if (recording) {
      mediaRecRef.current?.stop();
      setRecording(false);
      if (recTimerRef.current) {
        window.clearInterval(recTimerRef.current);
        recTimerRef.current = null;
      }
      return;
    }
    setError(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const mimeType = MediaRecorder.isTypeSupported("audio/webm;codecs=opus")
        ? "audio/webm;codecs=opus"
        : MediaRecorder.isTypeSupported("audio/mp4")
          ? "audio/mp4"
          : "";
      const recorder = mimeType ? new MediaRecorder(stream, { mimeType }) : new MediaRecorder(stream);
      recChunksRef.current = [];
      recorder.ondataavailable = (ev) => {
        if (ev.data.size > 0) recChunksRef.current.push(ev.data);
      };
      recorder.onstop = () => {
        stream.getTracks().forEach((t) => t.stop());
        const blob = new Blob(recChunksRef.current, { type: recorder.mimeType || "audio/webm" });
        const localUrl = URL.createObjectURL(blob);
        setRecPreviewUrl(localUrl);
        const ext = blob.type.includes("mp4") ? "m4a" : "webm";
        const file = new File([blob], `mic-clone-${Date.now()}.${ext}`, { type: blob.type });
        setRecUploading(true);
        void api
          .uploadRefFile(file)
          .then((res) => setRefAudioUrl(res.url))
          .catch((err) => setError(err instanceof Error ? err.message : String(err)))
          .finally(() => setRecUploading(false));
      };
      mediaRecRef.current = recorder;
      recorder.start();
      setRecSeconds(0);
      setRecording(true);
      recTimerRef.current = window.setInterval(() => setRecSeconds((s) => s + 1), 1000);
    } catch (err) {
      setError(`麦克风录音不可用：${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [resultAudio, setResultAudio] = useState<{
    url: string;
    durationMs: number;
    inferMs: number;
    backend: string;
  } | null>(null);

  const voicesQuery = useQuery({
    queryKey: ["tts-voices"],
    queryFn: () => api.listTtsVoices(),
  });

  const deleteVoiceMut = useMutation({
    mutationFn: (id: string) => api.deleteTtsVoice(id),
    onSuccess: () => void qc.invalidateQueries({ queryKey: ["tts-voices"] }),
  });

  const ttsHistory = useMemo(
    () => recentHistory.filter((r) => r.source === "tts" && r.files.length > 0).slice(0, 20),
    [recentHistory]
  );

  const available = Boolean(voicesQuery.data?.available);
  const presetSpeakers = voicesQuery.data?.preset_speakers ?? [];
  const customVoices = voicesQuery.data?.custom_voices ?? [];

  const handleSynthesize = async () => {
    if (!text.trim() || busy) return;
    setBusy(true);
    setError(null);
    try {
      const res = await api.synthesizeSpeech({
        input: text.trim(),
        voice: mode === "design" ? "design" : voice,
        model: mode === "design" ? "qwen3-tts-design" : mode === "clone" ? "qwen3-tts-clone" : "qwen3-tts",
        model_size: modelSize,
        instruct: mode === "design" || mode === "speech" ? instruct.trim() || undefined : undefined,
        language,
        response_format: format,
        ref_audio_url: mode === "clone" && refAudioUrl ? refAudioUrl : undefined,
        ref_text: mode === "clone" && refText ? refText : undefined,
      });
      setResultAudio({
        url: res.url,
        durationMs: res.duration_ms,
        inferMs: res.inference_ms,
        backend: res.backend,
      });
      void qc.invalidateQueries({ queryKey: ["history"] });
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  const handleRegisterVoice = async () => {
    if (!cloneVoiceId.trim() || !cloneName.trim() || !refAudioUrl.trim() || busy) return;
    setBusy(true);
    setError(null);
    try {
      await api.extractVoiceEmbedding({
        voice_id: cloneVoiceId.trim(),
        name: cloneName.trim(),
        ref_audio_url: refAudioUrl.trim(),
        ref_text: refText.trim() || undefined,
        language,
        model_size: modelSize,
      });
      setCloneVoiceId("");
      setCloneName("");
      void qc.invalidateQueries({ queryKey: ["tts-voices"] });
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="flex min-h-0 flex-1 overflow-hidden">
      {/* Left Voice Library Sidebar (Bottom Sheet < lg, Docked Sidebar >= lg) */}
      {mobileVoicesOpen && (
        <div
          className="fixed inset-0 z-40 bg-black/55 backdrop-blur-[2px] lg:hidden"
          onClick={() => setMobileVoicesOpen(false)}
        />
      )}
      <aside
        className={`${
          mobileVoicesOpen
            ? "mobile-bottom-sheet safe-bottom fixed inset-x-0 bottom-0 z-50 flex max-h-[82dvh] w-full rounded-t-2xl border-t border-[var(--border-strong)] shadow-2xl"
            : "hidden"
        } shrink-0 flex-col overflow-hidden bg-[var(--bg-panel)] lg:static lg:z-auto lg:flex lg:w-76 lg:max-h-none lg:rounded-none lg:border-r lg:border-t-0 lg:border-[var(--border-hairline)] lg:shadow-none`}
      >
        <div
          className="shrink-0 border-b border-[var(--border-hairline)] px-4 pb-3 pt-2 lg:pt-3"
          onTouchStart={(e) => {
            (e.currentTarget as HTMLElement).dataset.dragY = String(e.touches[0]?.clientY ?? 0);
          }}
          onTouchEnd={(e) => {
            const startY = Number((e.currentTarget as HTMLElement).dataset.dragY ?? 0);
            const endY = e.changedTouches[0]?.clientY ?? startY;
            if (endY - startY > 56) setMobileVoicesOpen(false);
          }}
        >
          <div className="mx-auto mb-2 h-1 w-10 rounded-full bg-[var(--border-strong)] lg:hidden" />
          <div className="flex items-center justify-between">
          <div className="flex items-center gap-2">
            <Mic className="h-4 w-4 text-[var(--accent)]" />
            <span className="text-xs font-semibold">音色与声纹库</span>
          </div>
          <div className="flex items-center gap-1.5">
            <span
              className={`font-mono-num rounded px-1.5 py-0.5 text-[10px] font-medium ${
                available ? "bg-[var(--ok-soft)] text-[var(--ok)]" : "bg-[var(--warn-soft)] text-[var(--warn)]"
              }`}
            >
              {available ? "TTS 在线" : "离线"}
            </span>
            <button
              type="button"
              onClick={() => setMobileVoicesOpen(false)}
              className="rounded-lg bg-[var(--accent)] px-3 py-1 text-xs font-semibold text-white lg:hidden"
            >
              完成
            </button>
          </div>
          </div>
        </div>

        <div className="min-h-0 flex-1 space-y-4 overflow-y-auto p-3.5">
          <div className="space-y-1.5">
            <div className="text-[11px] font-semibold text-[var(--ink-secondary)]">
              预设精品音色 ({presetSpeakers.length})
            </div>
            <div className="grid grid-cols-2 gap-1.5">
              {(presetSpeakers.length > 0
                ? presetSpeakers
                : [{ id: "vivian" }, { id: "serena" }, { id: "ryan" }, { id: "uncle_fu" }]
              ).map((sp) => (
                <button
                  key={sp.id}
                  type="button"
                  onClick={() => {
                    setVoice(sp.id);
                    setMode("speech");
                  }}
                  className={`rounded-md border px-2.5 py-1.5 text-left text-xs font-medium transition-colors ${
                    voice === sp.id && mode === "speech"
                      ? "border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]"
                      : "border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--ink-primary)] hover:border-[var(--border-strong)]"
                  }`}
                >
                  {sp.id}
                </button>
              ))}
            </div>
          </div>

          <div className="space-y-1.5 border-t border-[var(--border-hairline)] pt-3">
            <div className="text-[11px] font-semibold text-[var(--ink-secondary)]">
              已注册克隆声纹 ({customVoices.length})
            </div>
            {customVoices.length === 0 ? (
              <p className="rounded-md border border-dashed border-[var(--border-strong)] p-3 text-center text-[11px] text-[var(--ink-muted)]">
                切到「声音克隆建库」上传 3~10 秒干声，即可永久保存声纹并在资产库/分镜板复用。
              </p>
            ) : (
              customVoices.map((cv) => (
                <div
                  key={cv.id}
                  className={`flex items-center justify-between gap-2 rounded-md border p-2 text-xs ${
                    voice === cv.id
                      ? "border-[var(--accent)] bg-[var(--accent-soft)]"
                      : "border-[var(--border-hairline)] bg-[var(--bg-surface)]"
                  }`}
                >
                  <button
                    type="button"
                    onClick={() => {
                      setVoice(cv.id);
                      setMode("speech");
                    }}
                    className="min-w-0 flex-1 text-left"
                  >
                    <div className="truncate font-semibold text-[var(--ink-primary)]">{cv.name}</div>
                    <div className="font-mono-num truncate text-[10px] text-[var(--ink-muted)]">
                      {cv.id} · {cv.model_size}
                    </div>
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      if (confirm(`确认删除已保存声纹「${cv.name}」？`)) deleteVoiceMut.mutate(cv.id);
                    }}
                    aria-label="删除声纹"
                    className="text-[var(--ink-muted)] hover:text-[var(--danger)]"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </div>
              ))
            )}
          </div>
        </div>
      </aside>

      {/* Main TTS Studio */}
      <main className="flex min-w-0 flex-1 flex-col gap-4 overflow-y-auto p-3.5 sm:p-4">
        <div className="mx-auto w-full max-w-4xl space-y-4">
          {/* Mobile/Tablet Voice Picker Bar */}
          <div className="flex items-center justify-between gap-2 rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-panel)] px-3 py-2 lg:hidden">
            <div className="flex min-w-0 items-center gap-2 text-xs">
              <Mic className="h-4 w-4 shrink-0 text-[var(--accent)]" />
              <span className="text-[var(--ink-secondary)]">当前音色：</span>
              <span className="font-mono-num truncate font-semibold text-[var(--ink-primary)]">{voice}</span>
            </div>
            <button
              type="button"
              onClick={() => setMobileVoicesOpen(true)}
              className="shrink-0 rounded-lg bg-[var(--accent-soft)] px-3 py-1.5 text-xs font-semibold text-[var(--accent)]"
            >
              切换音色库
            </button>
          </div>
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h1 className="text-sm font-semibold text-[var(--ink-primary)]">Qwen3-TTS 语音合成与声纹克隆工坊</h1>
              <p className="text-xs text-[var(--ink-secondary)]">
                支持预设音色情感指令、一句话自然语言捏声（VoiceDesign）、3 秒参考音色零样本克隆与声纹 `.bin` 建库。
              </p>
            </div>
            <div className="inline-flex rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-panel)] p-0.5 text-xs">
              {(
                [
                  { id: "speech", label: "语音合成" },
                  { id: "design", label: "一句话捏声" },
                  { id: "clone", label: "声音克隆建库" },
                ] as const
              ).map((m) => (
                <button
                  key={m.id}
                  type="button"
                  onClick={() => setMode(m.id)}
                  className={`rounded-md px-3 py-1 font-medium ${
                    mode === m.id ? "bg-[var(--accent)] text-white" : "text-[var(--ink-secondary)]"
                  }`}
                >
                  {m.label}
                </button>
              ))}
            </div>
          </div>

          {error && (
            <div className="rounded-lg border border-[var(--danger)]/40 bg-[var(--danger-soft)] px-3 py-2 text-xs text-[var(--danger)]">
              {error}
            </div>
          )}

          {/* Synthesis Card */}
          <div className="space-y-3 rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-panel)] p-4">
            <div className="grid grid-cols-2 gap-2 sm:grid-cols-4 text-xs">
              <label className="space-y-1">
                <span className="text-[11px] text-[var(--ink-secondary)]">模型规格</span>
                <select
                  value={modelSize}
                  onChange={(e) => setModelSize(e.target.value as "0.6b" | "1.7b")}
                  className="font-mono-num w-full rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-1.5 text-xs"
                >
                  <option value="1.7b">1.7B (高表现力)</option>
                  <option value="0.6b">0.6B (极速低延迟)</option>
                </select>
              </label>
              <label className="space-y-1">
                <span className="text-[11px] text-[var(--ink-secondary)]">语种</span>
                <select
                  value={language}
                  onChange={(e) => setLanguage(e.target.value)}
                  className="w-full rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-1.5 text-xs"
                >
                  <option value="zh">中文 (zh)</option>
                  <option value="en">English (en)</option>
                  <option value="ja">日本語 (ja)</option>
                  <option value="ko">한국어 (ko)</option>
                </select>
              </label>
              <label className="space-y-1">
                <span className="text-[11px] text-[var(--ink-secondary)]">输出格式</span>
                <select
                  value={format}
                  onChange={(e) => setFormat(e.target.value as "opus" | "wav" | "mp3")}
                  className="font-mono-num w-full rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-1.5 text-xs"
                >
                  <option value="opus">Opus (体积小)</option>
                  <option value="wav">WAV (无损)</option>
                  <option value="mp3">MP3</option>
                </select>
              </label>
              <label className="space-y-1">
                <span className="text-[11px] text-[var(--ink-secondary)]">当前音色 ID</span>
                <input
                  type="text"
                  value={mode === "design" ? "design" : voice}
                  onChange={(e) => setVoice(e.target.value)}
                  disabled={mode === "design"}
                  className="font-mono-num w-full rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-1.5 text-xs disabled:opacity-50"
                />
              </label>
            </div>

            {(mode === "design" || mode === "speech") && (
              <label className="block space-y-1 text-xs">
                <span className="text-[11px] text-[var(--ink-secondary)]">
                  {mode === "design" ? "音色与情绪设计指令（必填）" : "情感/语气控制指令（1.7B 支持，可选）"}
                </span>
                <input
                  type="text"
                  value={instruct}
                  onChange={(e) => setInstruct(e.target.value)}
                  placeholder="如：低沉磁性的电影旁白男声，带悬疑克制的停顿"
                  className="w-full rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-3 py-2 text-xs"
                />
              </label>
            )}

            {mode === "clone" && (
              <div className="space-y-2.5 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-3">
                <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                  <span className="font-semibold text-[var(--ink-primary)]">参考干声音频（3~10 秒清晰人声）</span>
                  <button
                    type="button"
                    onClick={() => refAudioInputRef.current?.click()}
                    className="inline-flex items-center gap-1 rounded bg-[var(--accent-soft)] px-2.5 py-1 text-[11px] font-medium text-[var(--accent)]"
                  >
                    <Upload className="h-3 w-3" />
                    上传参考音频
                  </button>
                  <input
                    ref={refAudioInputRef}
                    type="file"
                    accept="audio/*"
                    className="hidden"
                    onChange={(e) => {
                      const f = e.target.files?.[0];
                      if (f) void api.uploadRefFile(f).then((r) => setRefAudioUrl(r.url));
                    }}
                  />
                </div>
                {/* Live Microphone Recording + 6 Teleprompter Scripts (Legacy parity!) */}
                <div className="space-y-2.5 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-panel)] p-3">
                  <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                    <span className="font-semibold text-[var(--ink-primary)]">
                      现场麦克风录音与提词器（推荐朗读 6–10 秒）
                    </span>
                    <span className={`font-mono-num text-xs font-semibold ${recording ? "text-[var(--danger)]" : "text-[var(--ink-muted)]"}`}>
                      {String(Math.floor(recSeconds / 60)).padStart(2, "0")}:{String(recSeconds % 60).padStart(2, "0")}
                    </span>
                  </div>
                  <div className="no-scrollbar flex items-center gap-1.5 overflow-x-auto pb-0.5">
                    {TELEPROMPTER_SCRIPTS.map((sc) => (
                      <button
                        key={sc.label}
                        type="button"
                        onClick={() => setRefText(sc.text)}
                        className={`shrink-0 rounded-full border px-2.5 py-0.5 text-[11px] ${
                          refText === sc.text
                            ? "border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]"
                            : "border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--ink-secondary)]"
                        }`}
                      >
                        {sc.label}
                      </button>
                    ))}
                  </div>
                  <div className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-2.5 text-xs leading-relaxed text-[var(--ink-primary)]">
                    {refText || TELEPROMPTER_SCRIPTS[0].text}
                  </div>
                  <div className="flex flex-wrap items-center gap-2">
                    <button
                      type="button"
                      onClick={() => void toggleRecording()}
                      className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-2 text-xs font-semibold text-white ${
                        recording ? "bg-[var(--danger)]" : "bg-[var(--accent)] hover:bg-[var(--accent-hover)]"
                      }`}
                    >
                      {recording ? <Square className="h-3.5 w-3.5 fill-current" /> : <Mic className="h-3.5 w-3.5" />}
                      {recording ? "停止录音并自动上传" : "开始朗读录音"}
                    </button>
                    {recUploading && <span className="text-xs text-[var(--accent)]">正在上传录音…</span>}
                    {recPreviewUrl && !recording && (
                      <audio src={recPreviewUrl} controls className="h-8 max-w-full flex-1" />
                    )}
                  </div>
                </div>

                <input
                  type="text"
                  value={refAudioUrl}
                  onChange={(e) => setRefAudioUrl(e.target.value)}
                  placeholder="/files/refs/ref-xxx.wav 或上传文件自动填入"
                  className="font-mono-num w-full rounded border border-[var(--border-hairline)] bg-[var(--bg-panel)] px-2.5 py-1.5 text-xs"
                />
                <input
                  type="text"
                  value={refText}
                  onChange={(e) => setRefText(e.target.value)}
                  placeholder="参考音频对应的精准文字内容（可提升克隆相似度）"
                  className="w-full rounded border border-[var(--border-hairline)] bg-[var(--bg-panel)] px-2.5 py-1.5 text-xs"
                />
                <div className="grid grid-cols-1 gap-2 pt-1 sm:grid-cols-[1fr_1fr_auto]">
                  <input
                    type="text"
                    value={cloneVoiceId}
                    onChange={(e) => setCloneVoiceId(e.target.value.replace(/[^a-zA-Z0-9._-]/g, ""))}
                    placeholder="英文声纹 ID（如 xiaowei）"
                    className="font-mono-num rounded border border-[var(--border-hairline)] bg-[var(--bg-panel)] px-2.5 py-1.5 text-xs"
                  />
                  <input
                    type="text"
                    value={cloneName}
                    onChange={(e) => setCloneName(e.target.value)}
                    placeholder="显示名称（如 小薇-温柔版）"
                    className="rounded border border-[var(--border-hairline)] bg-[var(--bg-panel)] px-2.5 py-1.5 text-xs"
                  />
                  <button
                    type="button"
                    disabled={!cloneVoiceId.trim() || !cloneName.trim() || !refAudioUrl.trim() || busy}
                    onClick={() => void handleRegisterVoice()}
                    className="inline-flex items-center justify-center gap-1 rounded-md border border-[var(--accent)] bg-[var(--accent-soft)] px-3 py-1.5 text-xs font-medium text-[var(--accent)] hover:bg-[var(--accent)] hover:text-white disabled:opacity-40"
                  >
                    <Plus className="h-3.5 w-3.5" />
                    提取并入库
                  </button>
                </div>
              </div>
            )}

            <div className="space-y-1">
              <div className="flex items-center justify-between text-[11px] text-[var(--ink-secondary)]">
                <span>合成文本（支持多音字注音语法 <code className="font-mono-num">{`{银行|yín háng}`}</code>）</span>
                <span className="font-mono-num">{text.length} 字</span>
              </div>
              <textarea
                rows={4}
                value={text}
                onChange={(e) => setText(e.target.value)}
                placeholder="输入要朗读的台词、旁白或播客文案…"
                className="w-full rounded-lg border border-[var(--border-strong)] bg-[var(--bg-surface)] p-3 text-xs leading-relaxed text-[var(--ink-primary)] outline-none focus:border-[var(--accent)]"
              />
            </div>

            <div className="flex justify-end">
              <button
                type="button"
                disabled={!text.trim() || busy || !available}
                onClick={() => void handleSynthesize()}
                className="inline-flex items-center gap-1.5 rounded-lg bg-[var(--accent)] px-4 py-2 text-xs font-semibold text-white hover:bg-[var(--accent-hover)] disabled:opacity-40"
              >
                <Sparkles className="h-3.5 w-3.5" />
                {busy ? "合成中…" : "生成语音"}
              </button>
            </div>
          </div>

          {/* Active Result Audio Player */}
          {resultAudio && (
            <div className="space-y-2.5 rounded-xl border border-[var(--accent-border)] bg-[var(--bg-panel)] p-4">
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                <span className="inline-flex items-center gap-1.5 font-semibold text-[var(--ink-primary)]">
                  <Volume2 className="h-4 w-4 text-[var(--accent)]" />
                  合成完成
                </span>
                <div className="flex flex-wrap items-center gap-2 font-mono-num text-[11px] text-[var(--ink-secondary)]">
                  <span>时长 {(resultAudio.durationMs / 1000).toFixed(2)}s</span>
                  <span>耗时 {(resultAudio.inferMs / 1000).toFixed(2)}s</span>
                  <button
                    type="button"
                    onClick={() => {
                      void copyText(resultAudio.url).then((ok) => {
                        showToast(ok ? "已复制音频 /files/ 链接" : "复制失败，请手动选中复制", ok ? "ok" : "warn");
                      });
                    }}
                    className="inline-flex items-center gap-1 rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-0.5 text-[var(--ink-primary)] hover:border-[var(--accent)] hover:text-[var(--accent)]"
                  >
                    <Copy className="h-3 w-3" />
                    复制链接
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      setRefAudioUrl(resultAudio.url);
                      setRefText(text.trim());
                      setMode("clone");
                      showToast("已填入声音克隆参考音频与文本", "ok");
                    }}
                    className="inline-flex items-center gap-1 rounded border border-[var(--accent-border)] bg-[var(--accent-soft)] px-2 py-0.5 text-[var(--accent)] hover:bg-[var(--accent)] hover:text-white"
                  >
                    <AudioLines className="h-3 w-3" />
                    用作克隆参考
                  </button>
                  <a
                    href={resolveMediaUrl(resultAudio.url)}
                    download
                    className="inline-flex items-center gap-1 text-[var(--accent)] hover:underline"
                  >
                    <Download className="h-3.5 w-3.5" />
                    下载
                  </a>
                </div>
              </div>
              <audio src={resolveMediaUrl(resultAudio.url)} controls autoPlay className="w-full" />
            </div>
          )}

          {/* Recent TTS History */}
          {ttsHistory.length > 0 && (
            <div className="space-y-2 rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-panel)] p-4">
              <h2 className="text-xs font-semibold text-[var(--ink-secondary)]">近期语音记录</h2>
              <div className="space-y-2">
                {ttsHistory.map((rec) => {
                  const url = `/files/${rec.files[0]}`;
                  return (
                    <div
                      key={rec.id}
                      className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-2.5"
                    >
                      <div className="min-w-0 flex-1">
                        <p className="truncate text-xs text-[var(--ink-primary)]">{rec.prompt}</p>
                        <span className="font-mono-num text-[10px] text-[var(--ink-muted)]">{rec.model}</span>
                      </div>
                      <div className="flex flex-wrap items-center gap-1.5">
                        <button
                          type="button"
                          onClick={() => {
                            void copyText(url).then((ok) => {
                              showToast(ok ? "已复制音频 /files/ 链接" : "复制失败，请手动选中复制", ok ? "ok" : "warn");
                            });
                          }}
                          title="复制音频链接"
                          className="rounded border border-[var(--border-hairline)] p-1.5 text-[var(--ink-secondary)] hover:border-[var(--accent)] hover:text-[var(--accent)]"
                        >
                          <Copy className="h-3.5 w-3.5" />
                        </button>
                        <button
                          type="button"
                          onClick={() => {
                            setRefAudioUrl(url);
                            setRefText(rec.prompt);
                            setMode("clone");
                            showToast("已填入声音克隆参考音频", "ok");
                          }}
                          title="用作克隆参考"
                          className="inline-flex items-center gap-1 rounded border border-[var(--accent-border)] bg-[var(--accent-soft)] px-2 py-1 text-[11px] font-medium text-[var(--accent)] hover:bg-[var(--accent)] hover:text-white"
                        >
                          <AudioLines className="h-3 w-3" />
                          克隆参考
                        </button>
                        <audio src={resolveMediaUrl(url)} controls className="h-8 w-52 max-w-full" />
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          )}
        </div>
      </main>
    </div>
  );
}
