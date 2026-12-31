/**
 * Hover/focus help balloon fed live by the capabilities catalog
 * (``GET /api/capabilities``).
 *
 * Renders a small ``?`` icon next to a control; on hover or keyboard focus it
 * opens a dark floating balloon with three sections — Qué hace, Cuándo usarlo
 * (soft green) and Cuándo evitarlo (soft amber) — read from the catalog entry
 * for ``optionKey``. For enum controls (``dialogue_engine``, ``clip_route``,
 * ``backend``, ``subtitle_style``) the balloon reflects the CURRENTLY SELECTED
 * value's own entry, and ``grade_preset`` additionally shows the selected
 * look's human description from ``grade_looks``.
 *
 * No native ``title`` is used: the balloon is rendered by React so it can be
 * styled and read live data.
 */

import { useState, type ReactNode } from "react";
import { HelpCircle } from "lucide-react";

import { findOption, findValueOption } from "../lib/capabilities";
import { useCapabilities } from "../lib/useCapabilities";
import { cn } from "../lib/utils";

export interface HelpTipProps {
  /** Capabilities catalog key (e.g. ``"clip_route"``, ``"show_hook"``). */
  optionKey: string;
  /** Current selected value for enum controls — shows that option's own text. */
  value?: unknown;
  className?: string;
}

export function HelpTip({ optionKey, value, className }: HelpTipProps) {
  const caps = useCapabilities();
  const [open, setOpen] = useState(false);

  const generic = caps ? findOption(caps, optionKey) : undefined;
  const hasValue = value !== undefined && value !== null;
  const specific =
    caps && hasValue ? findValueOption(caps, optionKey, value) : undefined;
  const gradeLook =
    caps && optionKey === "grade_preset" && typeof value === "string"
      ? caps.grade_looks?.[value]
      : undefined;

  const what = specific?.what_it_does ?? generic?.what_it_does;
  const useWhen = specific?.when_to_use ?? generic?.when_to_use;
  const avoidWhen = specific?.when_not_to_use ?? generic?.when_not_to_use;

  // Nothing to say yet (catalog still loading / unknown key): no dead icon.
  if (!what && !useWhen && !avoidWhen && !gradeLook) return null;

  return (
    <span className={cn("relative inline-flex align-middle", className)}>
      <button
        type="button"
        aria-label={`Ayuda: ${optionKey}`}
        onMouseEnter={() => setOpen(true)}
        onMouseLeave={() => setOpen(false)}
        onFocus={() => setOpen(true)}
        onBlur={() => setOpen(false)}
        className="inline-flex cursor-help text-studio-muted/70 transition-colors hover:text-studio-bright focus:text-studio-bright focus:outline-none"
      >
        <HelpCircle className="h-3.5 w-3.5" />
      </button>
      {open && (
        <span
          role="tooltip"
          className="absolute left-0 top-full z-50 mt-1.5 w-64 max-w-[75vw] normal-case rounded-lg border border-studio-border-strong bg-studio-raised/95 p-3 text-left font-normal shadow-xl shadow-black/50 backdrop-blur-sm"
        >
          {hasValue && (
            <span className="mb-1.5 block text-[10px] font-semibold uppercase tracking-wider text-cyan-300/80">
              Seleccionado: {String(value)}
            </span>
          )}
          {what && (
            <span className="block text-[11px] leading-relaxed text-studio-text">
              {what}
            </span>
          )}
          {useWhen && (
            <span className="mt-1.5 block text-[11px] leading-relaxed text-emerald-300/90">
              <span className="font-semibold">Cuándo usarlo:</span> {useWhen}
            </span>
          )}
          {avoidWhen && (
            <span className="mt-1 block text-[11px] leading-relaxed text-amber-300/90">
              <span className="font-semibold">Cuándo evitarlo:</span>{" "}
              {avoidWhen}
            </span>
          )}
          {gradeLook && (
            <span className="mt-1.5 block border-t border-studio-border pt-1.5 text-[11px] leading-relaxed text-studio-muted">
              {gradeLook}
            </span>
          )}
        </span>
      )}
    </span>
  );
}

/**
 * Convenience wrapper for ``Field label={...}``: renders the label text plus an
 * inline help balloon. The label text keeps the field's uppercase styling; the
 * balloon resets it.
 */
export function LabeledTip({
  optionKey,
  value,
  children,
}: {
  optionKey: string;
  value?: unknown;
  children: ReactNode;
}) {
  return (
    <span className="inline-flex items-center gap-1">
      {children}
      <HelpTip optionKey={optionKey} value={value} />
    </span>
  );
}