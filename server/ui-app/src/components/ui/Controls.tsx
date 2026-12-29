import type { ButtonHTMLAttributes, ReactNode } from "react";

export type UiButtonVariant = "primary" | "accent" | "secondary" | "soft" | "ghost" | "danger";
export type UiButtonSize = "xs" | "sm" | "md" | "icon";

export interface UiButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: UiButtonVariant;
  size?: UiButtonSize;
}

const VARIANT_CLASS: Record<UiButtonVariant, string> = {
  primary: "ui-btn-primary",
  accent: "ui-btn-accent",
  secondary: "ui-btn-secondary",
  soft: "ui-btn-soft",
  ghost: "ui-btn-ghost",
  danger: "ui-btn-danger",
};

const SIZE_CLASS: Record<UiButtonSize, string> = {
  xs: "ui-btn-xs",
  sm: "ui-btn-sm",
  md: "ui-btn-md",
  icon: "ui-btn-icon",
};

export function UiButton({
  variant = "secondary",
  size = "sm",
  type = "button",
  className = "",
  ...rest
}: UiButtonProps) {
  return (
    <button
      type={type}
      className={`ui-btn ${VARIANT_CLASS[variant]} ${SIZE_CLASS[size]} ${className}`.trim()}
      {...rest}
    />
  );
}

export interface UiSegmentedOption<T extends string | number> {
  value: T;
  label: ReactNode;
  disabled?: boolean;
  title?: string;
}

export interface UiSegmentedProps<T extends string | number> {
  options: ReadonlyArray<UiSegmentedOption<T>>;
  value: T;
  onChange: (value: T) => void;
  ariaLabel?: string;
  tone?: "neutral" | "accent";
  columns?: number;
  className?: string;
}

export function UiSegmented<T extends string | number>({
  options,
  value,
  onChange,
  ariaLabel,
  tone = "neutral",
  columns,
  className = "",
}: UiSegmentedProps<T>) {
  const cols = columns ?? options.length;
  return (
    <div
      role="group"
      aria-label={ariaLabel}
      style={{ gridTemplateColumns: `repeat(${cols}, minmax(0, 1fr))` }}
      className={`ui-segmented w-full ${className}`.trim()}
    >
      {options.map((opt) => {
        const active = opt.value === value;
        return (
          <button
            key={String(opt.value)}
            type="button"
            disabled={opt.disabled}
            title={opt.title}
            aria-pressed={active}
            data-active={active ? "true" : "false"}
            data-tone={tone}
            onClick={() => {
              if (!opt.disabled) onChange(opt.value);
            }}
            className="ui-segmented-item font-mono-num"
          >
            {opt.label}
          </button>
        );
      })}
    </div>
  );
}
