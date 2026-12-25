import { Component, type ErrorInfo, type ReactNode } from "react";
import { AlertTriangle, RefreshCw, RotateCcw } from "lucide-react";
import { isChunkLoadError, tryRecoverFromChunkError } from "../lib/chunkRecovery";

interface ErrorBoundaryProps {
  children: ReactNode;
  resetKey?: string;
  onBackHome?: () => void;
}

interface ErrorBoundaryState {
  error: Error | null;
}

export class ErrorBoundary extends Component<ErrorBoundaryProps, ErrorBoundaryState> {
  state: ErrorBoundaryState = { error: null };

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return { error };
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error("[Studio UI ErrorBoundary]", error, info.componentStack);
    if (isChunkLoadError(error)) {
      tryRecoverFromChunkError();
    }
  }

  componentDidUpdate(prevProps: ErrorBoundaryProps) {
    if (prevProps.resetKey !== this.props.resetKey && this.state.error) {
      this.setState({ error: null });
    }
  }

  render() {
    if (!this.state.error) return this.props.children;
    const isStaleChunk = isChunkLoadError(this.state.error);
    return (
      <div className="flex min-h-0 flex-1 items-center justify-center p-6">
        <div className="w-full max-w-md space-y-3 rounded-2xl border border-[var(--danger)]/40 bg-[var(--bg-panel)] p-5 shadow-xl">
          <div className="flex items-center gap-2 text-sm font-semibold text-[var(--danger)]">
            <AlertTriangle className="h-5 w-5 shrink-0" />
            <span>{isStaleChunk ? "检测到新版本已发布" : "页面渲染发生异常"}</span>
          </div>
          {isStaleChunk ? (
            <p className="text-xs leading-relaxed text-[var(--ink-secondary)]">
              当前标签页停留在旧版本，服务端前端资源已更新。刷新页面即可加载最新版（工作台草稿与参考图已自动保留）。
            </p>
          ) : (
            <p className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-3 font-mono-num text-xs break-words text-[var(--ink-secondary)]">
              {this.state.error.message || String(this.state.error)}
            </p>
          )}
          <div className="flex items-center gap-2">
            {isStaleChunk ? (
              <button
                type="button"
                onClick={() => window.location.reload()}
                className="inline-flex items-center gap-1.5 rounded-lg bg-[var(--accent)] px-3.5 py-2 text-xs font-semibold text-white hover:bg-[var(--accent-hover)]"
              >
                <RefreshCw className="h-3.5 w-3.5" />
                刷新加载最新版
              </button>
            ) : (
              <button
                type="button"
                onClick={() => this.setState({ error: null })}
                className="inline-flex items-center gap-1.5 rounded-lg bg-[var(--accent)] px-3.5 py-2 text-xs font-semibold text-white hover:bg-[var(--accent-hover)]"
              >
                <RotateCcw className="h-3.5 w-3.5" />
                重试渲染
              </button>
            )}
            {this.props.onBackHome && (
              <button
                type="button"
                onClick={() => {
                  this.setState({ error: null });
                  this.props.onBackHome?.();
                }}
                className="rounded-lg border border-[var(--border-strong)] bg-[var(--bg-surface)] px-3.5 py-2 text-xs font-medium text-[var(--ink-primary)] hover:bg-[var(--bg-hover)]"
              >
                返回工作台
              </button>
            )}
          </div>
        </div>
      </div>
    );
  }
}
