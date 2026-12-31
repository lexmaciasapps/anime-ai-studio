/** Shared dark-studio UI primitives (cards, buttons, inputs, status pills). */

import type { ReactNode } from "react";
import { Loader2 } from "lucide-react";

import { cn } from "../lib/utils";
import type { AssetStatus, CapabilitiesOption, JobStatus } from "../types/studio";

// ---------------------------------------------------------------------------
// Layout
// ---------------------------------------------------------------------------

export function Card({
  title,
  subtitle,
  actions,
  children,
  className,
}: {
  title?: ReactNode;
  subtitle?: ReactNode;
  actions?: ReactNode;
  children: ReactNode;
  className?: string;
}) {
  return (
    <section
      className={cn(
        "rounded-lg border border-studio-border bg-studio-surface",
        className,
      )}
    >
      {(title || actions) && (
        <header className="flex items-start justify-between gap-3 border-b border-studio-border px-4 py-3">
          <div>
            {title && (
              <h2 className="text-sm font-semibold tracking-wide text-studio-bright">
                {title}
              </h2>
            )}
            {subtitle && (
              <p className="mt-0.5 text-xs text-studio-muted">{subtitle}</p>
            )}
          </div>
          {actions && <div className="flex shrink-0 items-center gap-2">{actions}</div>}
        </header>
      )}
      <div className="px-4 py-3">{children}</div>
    </section>
  );
}

export function Empty({ children }: { children: ReactNode }) {
  return (
    <p className="rounded border border-dashed border-studio-border px-3 py-4 text-center text-xs text-studio-muted">
      {children}
    </p>
  );
}

export function ErrorNote({ message }: { message: string | null }) {
  if (!message) return null;
  return (
    <p className="rounded border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-300">
      {message}
    </p>
  );
}

export function Note({ children }: { children: ReactNode }) {
  return (
    <p className="rounded border border-studio-border bg-studio-raised px-3 py-2 text-xs text-studio-muted">
      {children}
    </p>
  );
}

export function Spinner({ label }: { label?: string }) {
  return (
    <span className="inline-flex items-center gap-2 text-xs text-studio-muted">
      <Loader2 className="h-4 w-4 animate-spin" />
      {label}
    </span>
  );
}

// ---------------------------------------------------------------------------
// Buttons
// ---------------------------------------------------------------------------

type BtnVariant = "primary" | "ghost" | "danger" | "accent";

const BTN_STYLES: Record<BtnVariant, string> = {
  primary:
    "bg-indigo-600 text-white hover:bg-indigo-500 disabled:bg-indigo-600/40",
  accent:
    "bg-cyan-600 text-white hover:bg-cyan-500 disabled:bg-cyan-600/40",
  ghost:
    "border border-studio-border bg-studio-raised text-studio-text hover:border-studio-border-strong hover:text-studio-bright disabled:opacity-50",
  danger:
    "border border-rose-500/40 bg-rose-500/10 text-rose-300 hover:bg-rose-500/20 disabled:opacity-50",
};

export function Btn({
  children,
  onClick,
  variant = "primary",
  disabled,
  busy,
  className,
  title,
}: {
  children: ReactNode;
  onClick?: () => void;
  variant?: BtnVariant;
  disabled?: boolean;
  busy?: boolean;
  className?: string;
  title?: string;
}) {
  return (
    <button
      type="button"
      title={title}
      disabled={disabled || busy}
      onClick={onClick}
      className={cn(
        "inline-flex items-center justify-center gap-1.5 rounded px-3 py-1.5 text-xs font-medium transition-colors disabled:cursor-not-allowed",
        BTN_STYLES[variant],
        className,
      )}
    >
      {busy && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
      {children}
    </button>
  );
}

// ---------------------------------------------------------------------------
// Form controls
// ---------------------------------------------------------------------------

export function Field({
  label,
  hint,
  children,
  className,
}: {
  label: ReactNode;
  hint?: ReactNode;
  children: ReactNode;
  className?: string;
}) {
  return (
    <label className={cn("block", className)}>
      <span className="mb-1 block text-[11px] font-medium uppercase tracking-wider text-studio-muted">
        {label}
      </span>
      {children}
      {hint && <span className="mt-1 block text-[11px] text-studio-muted">{hint}</span>}
    </label>
  );
}

const INPUT_CLASS =
  "w-full rounded border border-studio-border bg-studio-raised px-2.5 py-1.5 text-xs text-studio-text placeholder:text-studio-muted/60 focus:border-indigo-500 focus:outline-none";

export function TextInput({
  value,
  onChange,
  placeholder,
  type = "text",
  className,
}: {
  value: string;
  onChange: (value: string) => void;
  placeholder?: string;
  type?: string;
  className?: string;
}) {
  return (
    <input
      type={type}
      value={value}
      placeholder={placeholder}
      onChange={(event) => onChange(event.target.value)}
      className={cn(INPUT_CLASS, className)}
    />
  );
}

export function TextArea({
  value,
  onChange,
  placeholder,
  rows = 3,
  className,
}: {
  value: string;
  onChange: (value: string) => void;
  placeholder?: string;
  rows?: number;
  className?: string;
}) {
  return (
    <textarea
      value={value}
      rows={rows}
      placeholder={placeholder}
      onChange={(event) => onChange(event.target.value)}
      className={cn(INPUT_CLASS, "resize-y leading-relaxed", className)}
    />
  );
}

export function NumberInput({
  value,
  onChange,
  step,
  min,
  max,
  className,
}: {
  value: number | null;
  onChange: (value: number | null) => void;
  step?: number;
  min?: number;
  max?: number;
  className?: string;
}) {
  return (
    <input
      type="number"
      value={value ?? ""}
      step={step}
      min={min}
      max={max}
      onChange={(event) =>
        onChange(event.target.value === "" ? null : Number(event.target.value))
      }
      className={cn(INPUT_CLASS, "font-mono", className)}
    />
  );
}

export interface SelectOption {
  value: string;
  label: string;
}

export function Select({
  value,
  onChange,
  options,
  className,
}: {
  value: string;
  onChange: (value: string) => void;
  options: ReadonlyArray<SelectOption | string>;
  className?: string;
}) {
  const normalized = options.map((option) =>
    typeof option === "string" ? { value: option, label: option } : option,
  );
  return (
    <select
      value={value}
      onChange={(event) => onChange(event.target.value)}
      className={cn(INPUT_CLASS, "cursor-pointer", className)}
    >
      {normalized.map((option) => (
        <option key={option.value} value={option.value}>
          {option.label}
        </option>
      ))}
    </select>
  );
}

export function Toggle({
  checked,
  onChange,
  label,
  hint,
}: {
  checked: boolean;
  onChange: (checked: boolean) => void;
  label: ReactNode;
  hint?: ReactNode;
}) {
  return (
    <label className="flex cursor-pointer items-start gap-2 select-none">
      <input
        type="checkbox"
        checked={checked}
        onChange={(event) => onChange(event.target.checked)}
        className="mt-0.5 h-3.5 w-3.5 shrink-0 accent-indigo-500"
      />
      <span>
        <span className="block text-xs text-studio-text">{label}</span>
        {hint && (
          <span className="mt-0.5 block text-[11px] text-studio-muted">{hint}</span>
        )}
      </span>
    </label>
  );
}

// ---------------------------------------------------------------------------
// Status pills
// ---------------------------------------------------------------------------

const ASSET_STYLES: Record<AssetStatus, string> = {
  pending: "border-studio-border bg-studio-raised text-studio-muted",
  rendered: "border-sky-500/30 bg-sky-500/10 text-sky-300",
  approved: "border-emerald-500/30 bg-emerald-500/10 text-emerald-300",
  needs_redo: "border-rose-500/40 bg-rose-500/10 text-rose-300",
};

export function StatusPill({
  status,
  label,
}: {
  status: AssetStatus;
  label: string;
}) {
  return (
    <span
      className={cn(
        "inline-flex items-center rounded border px-1.5 py-0.5 font-mono text-[10px] uppercase",
        ASSET_STYLES[status],
      )}
      title={`${label}: ${status}`}
    >
      {label} {status === "needs_redo" ? "!" : status === "rendered" || status === "approved" ? "✓" : "·"}
    </span>
  );
}

const JOB_STYLES: Record<JobStatus, string> = {
  queued: "border-studio-border bg-studio-raised text-studio-muted",
  running: "border-amber-500/40 bg-amber-500/10 text-amber-300",
  completed: "border-emerald-500/30 bg-emerald-500/10 text-emerald-300",
  failed: "border-rose-500/40 bg-rose-500/10 text-rose-300",
};

export function JobPill({ status }: { status: JobStatus }) {
  return (
    <span
      className={cn(
        "inline-flex items-center gap-1 rounded border px-1.5 py-0.5 font-mono text-[10px] uppercase",
        JOB_STYLES[status],
      )}
    >
      {status === "running" && (
        <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-amber-400" />
      )}
      {status}
    </span>
  );
}

export function Badge({
  children,
  tone = "neutral",
}: {
  children: ReactNode;
  tone?: "neutral" | "accent" | "good" | "bad" | "warn";
}) {
  const tones = {
    neutral: "border-studio-border bg-studio-raised text-studio-muted",
    accent: "border-cyan-500/30 bg-cyan-500/10 text-cyan-300",
    good: "border-emerald-500/30 bg-emerald-500/10 text-emerald-300",
    bad: "border-rose-500/40 bg-rose-500/10 text-rose-300",
    warn: "border-amber-500/40 bg-amber-500/10 text-amber-300",
  } as const;
  return (
    <span
      className={cn(
        "inline-flex items-center rounded border px-1.5 py-0.5 text-[10px] font-medium",
        tones[tone],
      )}
    >
      {children}
    </span>
  );
}

// ---------------------------------------------------------------------------
// Capability help
// ---------------------------------------------------------------------------

export function OptionHelp({ option }: { option?: CapabilitiesOption }) {
  if (!option) return null;
  return (
    <div className="mt-1.5 space-y-1 rounded border border-studio-border bg-studio-raised/60 px-2.5 py-2 text-[11px] leading-relaxed text-studio-muted">
      <p>{option.what_it_does}</p>
      <p>
        <span className="text-emerald-400/80">Use when:</span> {option.when_to_use}
      </p>
      <p>
        <span className="text-rose-400/80">Avoid when:</span> {option.when_not_to_use}
      </p>
    </div>
  );
}
