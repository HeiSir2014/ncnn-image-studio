import { useState } from "react";
import { Home, KeyRound } from "lucide-react";
import { api } from "../api/client";
import { getBrandName } from "../lib/analytics";

interface AuthGateProps {
  onSuccess: () => void;
}

export function AuthGate({ onSuccess }: AuthGateProps) {
  const [apiKey, setApiKey] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!apiKey.trim()) return;
    setError(null);
    setLoading(true);
    try {
      await api.login(apiKey.trim());
      onSuccess();
    } catch (err) {
      setError(err instanceof Error ? err.message : "API Key 验证失败，请检查配置");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="flex h-full w-full items-center justify-center bg-[var(--bg-canvas)] p-4">
      <form
        onSubmit={(e) => void handleSubmit(e)}
        className="w-full max-w-sm space-y-4 rounded-xl border border-[var(--border-strong)] bg-[var(--bg-panel)] p-6 shadow-2xl"
      >
        <div className="flex items-center gap-3">
          <img src="/assets/logo-sm.webp" alt={getBrandName()} className="h-9 w-9 rounded-lg object-contain" />
          <div>
            <h1 className="text-base font-semibold text-[var(--ink-primary)]">{getBrandName()}</h1>
            <p className="text-xs text-[var(--ink-secondary)]">请输入正式 API Key 验证会话</p>
          </div>
        </div>

        <label className="block space-y-1.5 text-xs">
          <span className="font-medium text-[var(--ink-secondary)]">API Key</span>
          <input
            type="password"
            autoFocus
            autoComplete="current-password"
            value={apiKey}
            onChange={(e) => setApiKey(e.target.value)}
            placeholder="sk-..."
            className="font-mono-num w-full rounded-md border border-[var(--border-strong)] bg-[var(--bg-surface)] px-3 py-2 text-xs text-[var(--ink-primary)] outline-none focus:border-[var(--accent)]"
          />
        </label>

        {error && <p className="text-xs text-[var(--danger)]">{error}</p>}

        <button
          type="submit"
          disabled={loading || !apiKey.trim()}
          className="inline-flex w-full items-center justify-center gap-1.5 rounded-lg bg-[var(--accent)] py-2 text-xs font-semibold text-white hover:bg-[var(--accent-hover)] disabled:opacity-40"
        >
          <KeyRound className="h-3.5 w-3.5" />
          {loading ? "验证中…" : "登录工作台"}
        </button>

        <div className="border-t border-[var(--border-hairline)] pt-3 text-center">
          <a
            href="/"
            className="inline-flex items-center gap-1 text-xs text-[var(--ink-secondary)] transition-colors hover:text-[var(--accent)]"
          >
            <Home className="h-3.5 w-3.5" />
            返回门户首页 / 免登录试用
          </a>
        </div>
      </form>
    </div>
  );
}
