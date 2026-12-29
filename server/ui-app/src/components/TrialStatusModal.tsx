import { useEffect, useRef, useState } from "react";
import { Check, Copy, KeyRound, LogIn, RefreshCw, ShieldCheck, Sparkles, Terminal } from "lucide-react";
import { api } from "../api/client";
import type { TrialQuotaSnapshot } from "../api/types";
import { copyText } from "../lib/clipboard";
import { showToast } from "../stores/toastStore";
import { ModalDialog } from "./ModalDialog";

interface TrialStatusModalProps {
  open: boolean;
  onClose: () => void;
  trial: TrialQuotaSnapshot | null;
  apiKey: string | null;
  rotating: boolean;
  onRotateKey: () => Promise<void>;
  focusLogin?: boolean;
}

export function TrialStatusModal({
  open,
  onClose,
  trial,
  apiKey,
  rotating,
  onRotateKey,
  focusLogin = false,
}: TrialStatusModalProps) {
  const [copiedKey, setCopiedKey] = useState(false);
  const [copiedAgent, setCopiedAgent] = useState(false);
  const [formalKey, setFormalKey] = useState("");
  const [loginBusy, setLoginBusy] = useState(false);
  const [loginError, setLoginError] = useState<string | null>(null);
  const formalKeyInputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (!open) {
      setLoginError(null);
      return;
    }
    if (focusLogin) {
      const t = window.setTimeout(() => formalKeyInputRef.current?.focus(), 60);
      return () => window.clearTimeout(t);
    }
  }, [open, focusLogin]);

  const handleFormalLogin = async (e: React.FormEvent) => {
    e.preventDefault();
    const key = formalKey.trim();
    if (!key || loginBusy) return;
    setLoginError(null);
    setLoginBusy(true);
    try {
      await api.login(key);
      showToast("正式密钥验证成功，正在切换至完整工作台…", "ok", 2000);
      window.location.assign("/workbench");
    } catch (err) {
      setLoginError(err instanceof Error ? err.message : "密钥无效，请核对后重试");
    } finally {
      setLoginBusy(false);
    }
  };

  const origin = typeof window !== "undefined" ? window.location.origin : "";
  const pct =
    trial && trial.pointsTotal > 0
      ? Math.max(0, Math.min(100, Math.round((trial.pointsRemaining / trial.pointsTotal) * 100)))
      : 0;
  const llmPct =
    trial && trial.llmTotal > 0
      ? Math.max(0, Math.min(100, Math.round((trial.llmRemaining / trial.llmTotal) * 100)))
      : 0;
  const expiresLabel = trial
    ? new Date(trial.expiresAt).toLocaleString("zh-CN", {
        month: "2-digit",
        day: "2-digit",
        hour: "2-digit",
        minute: "2-digit",
      })
    : "-";

  const agentDiscoverySnippet = `# AI Agent 免 API Key 公开试用注册（支持 PoW 防刷）
curl -s ${origin}/llms.txt`;

  const copyVal = async (val: string, kind: "key" | "agent") => {
    const ok = await copyText(val);
    if (ok) {
      if (kind === "key") {
        setCopiedKey(true);
        setTimeout(() => setCopiedKey(false), 1800);
      } else {
        setCopiedAgent(true);
        setTimeout(() => setCopiedAgent(false), 1800);
      }
      showToast("已复制到剪贴板", "ok", 1800);
    } else {
      showToast("复制失败，请手动选中复制", "warn", 2000);
    }
  };

  return (
    <ModalDialog
      open={open}
      onClose={onClose}
      title="公网免登录试用配额与临时 API Key"
      subtitle="按浏览器指纹 + IP 严格隔离数据 · 到期后自动清理"
      widthClass="w-[min(94vw,600px)]"
    >
      <div className="space-y-4 p-4 text-xs text-[var(--ink-secondary)]">
        {trial ? (
          <>
            {/* GPU Points & DeepSeek Quota Bars */}
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-panel)] p-3.5">
                <div className="flex items-center justify-between">
                  <span className="font-semibold text-[var(--ink-primary)]">GPU 算力点数</span>
                  <span className="font-mono-num text-sm font-semibold text-[var(--accent)]">
                    {trial.pointsRemaining} / {trial.pointsTotal} 点
                  </span>
                </div>
                <div className="mt-2 h-2 overflow-hidden rounded-full bg-[var(--bg-surface)]">
                  <div
                    className="h-full rounded-full bg-[var(--accent)] transition-all"
                    style={{ width: `${pct}%` }}
                  />
                </div>
                <p className="mt-2 text-[11px] leading-relaxed text-[var(--ink-muted)]">
                  生图 / 编辑 / 超分 / 服务端抠图 / TTS = 1 点 · 视频 = {trial.videoCostPoints} 点 · 浏览器 WASM 抠图免费
                </p>
              </div>

              <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-panel)] p-3.5">
                <div className="flex items-center justify-between">
                  <span className="font-semibold text-[var(--ink-primary)]">DeepSeek 润色 / 导演</span>
                  <span className="font-mono-num text-sm font-semibold text-[var(--ok)]">
                    {trial.llmRemaining} / {trial.llmTotal} 次
                  </span>
                </div>
                <div className="mt-2 h-2 overflow-hidden rounded-full bg-[var(--bg-surface)]">
                  <div
                    className="h-full rounded-full bg-[var(--ok)] transition-all"
                    style={{ width: `${llmPct}%` }}
                  />
                </div>
                <p className="mt-2 text-[11px] leading-relaxed text-[var(--ink-muted)]">
                  覆盖提示词润色、视频导演脚本、3D 场景搭建与视觉审片
                </p>
              </div>
            </div>

            {/* Policy Limits Summary */}
            <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-panel)] p-3.5">
              <div className="mb-2 flex items-center gap-1.5 font-semibold text-[var(--ink-primary)]">
                <ShieldCheck className="h-4 w-4 text-[var(--ok)]" />
                <span>数据隔离与参数上限</span>
              </div>
              <div className="grid grid-cols-2 gap-2 text-[11px] sm:grid-cols-3">
                <div className="rounded-lg bg-[var(--bg-surface)] px-2.5 py-1.5">
                  <div className="text-[var(--ink-muted)]">有效期至</div>
                  <div className="font-mono-num mt-0.5 font-medium text-[var(--ink-primary)]">{expiresLabel}</div>
                </div>
                <div className="rounded-lg bg-[var(--bg-surface)] px-2.5 py-1.5">
                  <div className="text-[var(--ink-muted)]">生图上限</div>
                  <div className="font-mono-num mt-0.5 font-medium text-[var(--ink-primary)]">
                    ≤ 1K · n=1 · ≤ {trial.maxRefImages} 参考图
                  </div>
                </div>
                <div className="rounded-lg bg-[var(--bg-surface)] px-2.5 py-1.5">
                  <div className="text-[var(--ink-muted)]">视频上限</div>
                  <div className="font-mono-num mt-0.5 font-medium text-[var(--ink-primary)]">
                    ≤ {trial.maxVideoRes} · ≤ {trial.maxVideoFrames} 帧
                  </div>
                </div>
              </div>
              <p className="mt-2 text-[11px] text-[var(--ink-muted)]">
                你的作品、参考图、角色资产、人脸库与音色均按当前试用 Key 严格隔离，其他访客无法查看或引用，过期后自动彻底清理。
              </p>
            </div>

            {/* Temporary Trial API Key */}
            <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-panel)] p-3.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-1.5 font-semibold text-[var(--ink-primary)]">
                  <KeyRound className="h-4 w-4 text-[var(--accent)]" />
                  <span>当前会话临时 API Key</span>
                </div>
                <button
                  type="button"
                  disabled={rotating}
                  onClick={() => void onRotateKey()}
                  className="inline-flex items-center gap-1 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-surface)] px-2.5 py-1 text-[11px] font-medium text-[var(--ink-primary)] hover:border-[var(--accent)] disabled:opacity-50"
                >
                  <RefreshCw className={`h-3 w-3 ${rotating ? "animate-spin" : ""}`} />
                  {apiKey ? "轮换新 Key" : "生成可复制 Key"}
                </button>
              </div>
              {apiKey ? (
                <div className="mt-2 flex items-center gap-2 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-2">
                  <code className="font-mono-num min-w-0 flex-1 truncate text-[11px] text-[var(--ink-primary)]">
                    {apiKey}
                  </code>
                  <button
                    type="button"
                    onClick={() => void copyVal(apiKey, "key")}
                    className="inline-flex shrink-0 items-center gap-1 rounded-md bg-[var(--accent)] px-2.5 py-1 text-[11px] font-medium text-white hover:bg-[var(--accent-hover)]"
                  >
                    {copiedKey ? <Check className="h-3 w-3" /> : <Copy className="h-3 w-3" />}
                    {copiedKey ? "已复制" : "复制"}
                  </button>
                </div>
              ) : (
                <p className="mt-2 text-[11px] text-[var(--ink-muted)]">
                  当前凭证前缀：<code className="font-mono-num text-[var(--ink-primary)]">{trial.keyPrefix}…</code>
                  （为保护密钥安全，刷新页面后仅保留哈希；如需复制到脚本或 Agent，点击右上角「生成可复制 Key」即可轮换并保留全部历史与剩余点数）。
                </p>
              )}
            </div>

            {/* Agent Self-Registration Guide */}
            <div className="rounded-xl border border-[var(--accent-border)] bg-[var(--accent-soft)]/50 p-3.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-1.5 font-semibold text-[var(--ink-primary)]">
                  <Terminal className="h-4 w-4 text-[var(--accent)]" />
                  <span>AI Agent 免 Key 自助注册入口</span>
                </div>
                <button
                  type="button"
                  onClick={() => void copyVal(agentDiscoverySnippet, "agent")}
                  className="inline-flex items-center gap-1 rounded-md border border-[var(--accent-border)] bg-[var(--bg-panel)] px-2 py-1 text-[11px] font-medium text-[var(--accent)] hover:bg-[var(--accent)] hover:text-white"
                >
                  {copiedAgent ? <Check className="h-3 w-3" /> : <Copy className="h-3 w-3" />}
                  复制引导命令
                </button>
              </div>
              <p className="mt-1.5 text-[11px] text-[var(--ink-secondary)]">
                将 <code className="font-mono-num text-[var(--ink-primary)]">{origin}/llms.txt</code> 或{" "}
                <code className="font-mono-num text-[var(--ink-primary)]">{origin}/openapi.json</code> 提供给 Claude Code / OpenClaw 等 Agent，即可自动完成 PoW 防刷验证并调用{" "}
                <code className="font-mono-num">POST /v1/trial/register</code> 领取独立试用 Key。
              </p>
            </div>
          </>
        ) : (
          <div className="flex items-center justify-center gap-2 py-6 text-[var(--ink-muted)]">
            <Sparkles className="h-4 w-4 animate-pulse" />
            <span>正在加载试用配额信息…</span>
          </div>
        )}

        {/* Switch to Formal API Key / Full Studio Session */}
        <form
          onSubmit={(e) => void handleFormalLogin(e)}
          className="space-y-2.5 rounded-xl border border-[var(--border-strong)] bg-[var(--bg-panel)] p-3.5"
        >
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-1.5 font-semibold text-[var(--ink-primary)]">
              <LogIn className="h-4 w-4 text-[var(--accent)]" />
              <span>已有正式 API Key？切换完整版登录</span>
            </div>
            <span className="text-[10px] text-[var(--ink-muted)]">解锁 2K / 不限配额</span>
          </div>
          <p className="text-[11px] leading-relaxed text-[var(--ink-muted)]">
            输入正式访问密钥后将切换会话并自动加载完整版工作台；原有试用会话互不干扰。
          </p>
          <div className="flex flex-col gap-2 sm:flex-row">
            <input
              ref={formalKeyInputRef}
              type="password"
              autoComplete="current-password"
              value={formalKey}
              onChange={(e) => setFormalKey(e.target.value)}
              placeholder="输入正式 API Key (sk-...)"
              className="font-mono-num min-w-0 flex-1 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-surface)] px-3 py-1.5 text-xs text-[var(--ink-primary)] outline-none focus:border-[var(--accent)]"
            />
            <button
              type="submit"
              disabled={loginBusy || !formalKey.trim()}
              className="inline-flex shrink-0 items-center justify-center gap-1.5 whitespace-nowrap rounded-lg bg-[var(--accent)] px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-[var(--accent-hover)] disabled:opacity-40"
            >
              <LogIn className="h-3.5 w-3.5" />
              {loginBusy ? "验证中…" : "登录切换"}
            </button>
          </div>
          {loginError && <p className="text-[11px] text-[var(--danger)]">{loginError}</p>}
        </form>
      </div>
    </ModalDialog>
  );
}
