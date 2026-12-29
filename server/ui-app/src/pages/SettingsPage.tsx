import { useEffect, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Check, Keyboard, Moon, Save, Settings, Sun, Monitor, Trash2 } from "lucide-react";
import { adminApi } from "../api/adminApi";
import { useColorScheme, type ColorSchemePref } from "../lib/theme";
import { showToast } from "../stores/toastStore";

export function SettingsPage() {
  const qc = useQueryClient();
  const { pref, setPref } = useColorScheme();

  const settingsQuery = useQuery({
    queryKey: ["settings"],
    queryFn: () => adminApi.getSettings(),
  });

  const [apiKey, setApiKey] = useState("");
  const [baseUrl, setBaseUrl] = useState("https://api.deepseek.com");
  const [model, setModel] = useState("deepseek-chat");
  const [savedOk, setSavedOk] = useState(false);

  useEffect(() => {
    const llm = settingsQuery.data?.llm;
    if (!llm) return;
    if (llm.baseUrl) setBaseUrl(llm.baseUrl);
    if (llm.model) setModel(llm.model);
  }, [settingsQuery.data]);

  const saveMut = useMutation({
    mutationFn: (clearKey?: boolean) =>
      adminApi.saveSettings({
        apiKey: clearKey ? undefined : apiKey.trim() || undefined,
        clearApiKey: clearKey || undefined,
        baseUrl: baseUrl.trim() || undefined,
        model: model.trim() || undefined,
      }),
    onSuccess: (_res, clearKey) => {
      setApiKey("");
      setSavedOk(true);
      setTimeout(() => setSavedOk(false), 2200);
      showToast(clearKey ? "已清除 DeepSeek API Key" : "已保存系统与 LLM 配置", "ok");
      void qc.invalidateQueries({ queryKey: ["settings"] });
      void qc.invalidateQueries({ queryKey: ["health"] });
    },
    onError: (err) => {
      showToast(`保存配置失败：${err instanceof Error ? err.message : String(err)}`, "error");
    },
  });

  const themeOptions: Array<{ id: ColorSchemePref; label: string; icon: React.ReactNode }> = [
    { id: "system", label: "跟随系统", icon: <Monitor className="h-3.5 w-3.5" /> },
    { id: "light", label: "浅色纸感", icon: <Sun className="h-3.5 w-3.5" /> },
    { id: "dark", label: "深色暗房", icon: <Moon className="h-3.5 w-3.5" /> },
  ];

  return (
    <div className="min-h-0 flex-1 overflow-y-auto p-4">
      <div className="mx-auto max-w-3xl space-y-5">
        <div className="flex items-center gap-2">
          <Settings className="h-4 w-4 text-[var(--accent)]" />
          <h1 className="text-sm font-semibold text-[var(--ink-primary)]">系统与外观设置</h1>
        </div>

        {/* Theme 3-state selector */}
        <section className="space-y-3 rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-panel)] p-4">
          <div>
            <h2 className="text-xs font-semibold text-[var(--ink-primary)]">界面主题（零闪烁 CSS color-scheme）</h2>
            <p className="text-xs text-[var(--ink-secondary)]">
              支持跨浏览器标签页自动同步，并兼容系统深浅色切换。
            </p>
          </div>
          <div className="grid grid-cols-3 gap-2">
            {themeOptions.map((opt) => (
              <button
                key={opt.id}
                type="button"
                onClick={() => {
                  setPref(opt.id);
                  showToast(`主题已切换：${opt.label}`, "info", 1800);
                }}
                className={`inline-flex items-center justify-center gap-1.5 rounded-lg border py-2 text-xs font-medium transition-colors ${
                  pref === opt.id
                    ? "border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]"
                    : "border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                }`}
              >
                {opt.icon}
                {opt.label}
              </button>
            ))}
          </div>
        </section>

        {/* DeepSeek Prompt Optimizer Configuration */}
        <section className="space-y-3 rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-panel)] p-4">
          <div className="flex items-center justify-between">
            <div>
              <h2 className="text-xs font-semibold text-[var(--ink-primary)]">DeepSeek 提示词润色与导演脚本引擎</h2>
              <p className="text-xs text-[var(--ink-secondary)]">
                状态：
                <strong className={settingsQuery.data?.llm.configured ? "text-[var(--ok)]" : "text-[var(--warn)]"}>
                  {settingsQuery.data?.llm.configured
                    ? `已配置 (${settingsQuery.data.llm.maskedKey ?? "***"})`
                    : "未配置"}
                </strong>
              </p>
            </div>
          </div>

          <form
            onSubmit={(e) => {
              e.preventDefault();
              saveMut.mutate(false);
            }}
            className="space-y-3"
          >
            <label className="block space-y-1 text-xs">
              <span className="text-[var(--ink-secondary)]">API Key（留空保持现有密钥不变）</span>
              <input
                type="password"
                value={apiKey}
                onChange={(e) => setApiKey(e.target.value)}
                placeholder="sk-..."
                className="font-mono-num w-full rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-3 py-2 text-xs"
              />
            </label>
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              <label className="block space-y-1 text-xs">
                <span className="text-[var(--ink-secondary)]">Base URL</span>
                <input
                  type="text"
                  value={baseUrl}
                  onChange={(e) => setBaseUrl(e.target.value)}
                  className="font-mono-num w-full rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-3 py-2 text-xs"
                />
              </label>
              <label className="block space-y-1 text-xs">
                <span className="text-[var(--ink-secondary)]">LLM 模型名</span>
                <input
                  type="text"
                  value={model}
                  onChange={(e) => setModel(e.target.value)}
                  className="font-mono-num w-full rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-3 py-2 text-xs"
                />
              </label>
            </div>
            {saveMut.isError && (
              <div className="rounded-md border border-[var(--danger)]/40 bg-[var(--danger-soft)] px-3 py-2 text-xs text-[var(--danger)]">
                保存失败：{saveMut.error instanceof Error ? saveMut.error.message : String(saveMut.error)}
              </div>
            )}
            <div className="flex flex-wrap items-center justify-between gap-2">
              {settingsQuery.data?.llm.configured ? (
                <button
                  type="button"
                  disabled={saveMut.isPending}
                  onClick={() => {
                    if (confirm("确认清除已保存的 DeepSeek API Key？")) saveMut.mutate(true);
                  }}
                  className="inline-flex items-center gap-1 rounded-md border border-[var(--danger)]/40 px-3 py-1.5 text-xs font-medium text-[var(--danger)] hover:bg-[var(--danger-soft)] disabled:opacity-40"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                  清除已保存密钥
                </button>
              ) : (
                <span />
              )}
              <div className="flex items-center gap-2">
                {savedOk && (
                  <span className="inline-flex items-center gap-1 text-xs text-[var(--ok)]">
                    <Check className="h-3.5 w-3.5" />
                    已保存
                  </span>
                )}
                <button
                  type="submit"
                  disabled={saveMut.isPending}
                  className="inline-flex items-center gap-1.5 rounded-md bg-[var(--accent)] px-4 py-1.5 text-xs font-semibold text-white hover:bg-[var(--accent-hover)] disabled:opacity-40"
                >
                  <Save className="h-3.5 w-3.5" />
                  保存配置
                </button>
              </div>
            </div>
          </form>
        </section>

        {/* Keyboard Shortcuts Reference */}
        <section className="space-y-3 rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-panel)] p-4">
          <div className="flex items-center gap-2">
            <Keyboard className="h-4 w-4 text-[var(--accent)]" />
            <h2 className="text-xs font-semibold text-[var(--ink-primary)]">全局快捷键速查</h2>
          </div>
          <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 text-xs">
            {[
              { k: "⌘K / Ctrl+K", desc: "打开全局命令面板" },
              { k: "⌘↵ / Ctrl+↵", desc: "工作台立即提交生成" },
              { k: "@", desc: "提示词中联想并自动挂载资产参考图" },
              { k: "?", desc: "打开快捷键速查浮层" },
              { k: "Esc", desc: "关闭任意原生弹窗" },
              { k: "拖放 PNG", desc: "拖入工作台自动解析 PNG Info 配方" },
            ].map((s) => (
              <div
                key={s.k}
                className="flex items-center justify-between rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-3 py-2"
              >
                <span className="text-[var(--ink-secondary)]">{s.desc}</span>
                <kbd className="font-mono-num rounded border border-[var(--border-strong)] bg-[var(--bg-panel)] px-1.5 py-0.5 text-[11px] font-semibold">
                  {s.k}
                </kbd>
              </div>
            ))}
          </div>
        </section>
      </div>
    </div>
  );
}
