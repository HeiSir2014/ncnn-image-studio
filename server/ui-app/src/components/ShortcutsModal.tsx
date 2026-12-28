import { ModalDialog } from "./ModalDialog";

interface ShortcutsModalProps {
  open: boolean;
  onClose: () => void;
}

const SHORTCUTS = [
  { key: "⌘K / Ctrl+K", desc: "打开全局命令面板（切视图、切模型、载配方、释放显存）" },
  { key: "⌘B / Ctrl+B", desc: "宽屏桌面端收起 / 展开左侧导航栏" },
  { key: "⌘Enter / Ctrl+Enter", desc: "工作台立即提交生成 / 加入队列" },
  { key: "@", desc: "在提示词中呼出资产库联想，自动挂载参考图与模型标签" },
  { key: "?", desc: "打开 / 关闭当前快捷键速查浮层" },
  { key: "Esc", desc: "关闭任意原生弹窗" },
  { key: "↑ / ↓ + Enter", desc: "命令面板中纯键盘上下选择并执行" },
  { key: "拖放 PNG 文件", desc: "拖入工作台自动解析 PNG Info 配方或添加为参考图" },
];

export function ShortcutsModal({ open, onClose }: ShortcutsModalProps) {
  return (
    <ModalDialog
      open={open}
      onClose={onClose}
      title="全局快捷键速查"
      subtitle="键盘优先的高效暗房工作流"
      widthClass="w-[min(90vw,540px)]"
    >
      <div className="space-y-2 p-4">
        {SHORTCUTS.map((s) => (
          <div
            key={s.key}
            className="flex items-center justify-between gap-3 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-panel)] px-3 py-2 text-xs"
          >
            <span className="text-[var(--ink-secondary)]">{s.desc}</span>
            <kbd className="font-mono-num shrink-0 rounded border border-[var(--border-strong)] bg-[var(--bg-surface)] px-2 py-0.5 text-[11px] font-semibold text-[var(--ink-primary)]">
              {s.key}
            </kbd>
          </div>
        ))}
      </div>
    </ModalDialog>
  );
}
