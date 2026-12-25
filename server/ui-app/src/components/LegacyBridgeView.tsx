import { ExternalLink } from "lucide-react";

interface LegacyBridgeViewProps {
  path: string;
  title: string;
  theme: "light" | "dark";
}

export function LegacyBridgeView({ path, title, theme }: LegacyBridgeViewProps) {
  const sep = path.includes("?") ? "&" : "?";
  const iframeSrc = `${path}${sep}embed=1&theme=${theme}`;

  return (
    <div className="flex min-h-0 flex-1 flex-col overflow-hidden">
      <div className="flex items-center justify-between border-b border-[var(--border-hairline)] bg-[var(--bg-panel)] px-4 py-1.5 text-xs">
        <span className="text-[var(--ink-secondary)]">
          当前模块：<strong className="text-[var(--ink-primary)]">{title}</strong>（Phase 2/3 迁移过渡视图，全部原有功能完整可用）
        </span>
        <a
          href={path}
          target="_blank"
          rel="noreferrer"
          className="inline-flex items-center gap-1 text-[var(--accent)] hover:underline"
        >
          新标签页打开
          <ExternalLink className="h-3 w-3" />
        </a>
      </div>
      <iframe
        title={title}
        src={iframeSrc}
        className="min-h-0 w-full flex-1 border-0 bg-[var(--bg-canvas)]"
      />
    </div>
  );
}
