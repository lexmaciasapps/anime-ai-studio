/**
 * Helpers over the capabilities catalog (``GET /api/capabilities``).
 *
 * The catalog is a dict of categories, each a list of ``_option`` entries.
 * Several entries can share the same ``key`` (one per enum ``value``), so
 * lookups match on key AND value when a specific variant is needed.
 */

import type { Capabilities, CapabilitiesOption } from "../types/studio";

export type CapabilityCategory =
  | "dialogue_engines"
  | "video_backends"
  | "scene_routes"
  | "visual_presets"
  | "framing_and_subtitles"
  | "casting_and_continuity"
  | "quality_and_selection"
  | "audio_and_pacing";

export function categoryOptions(
  caps: Capabilities,
  category: CapabilityCategory,
): CapabilitiesOption[] {
  return caps[category] ?? [];
}

/** First catalog entry with the given key, across every category. */
export function findOption(
  caps: Capabilities,
  key: string,
): CapabilitiesOption | undefined {
  for (const category of Object.keys(caps) as Array<keyof Capabilities>) {
    const list = caps[category];
    if (!Array.isArray(list)) continue;
    for (const entry of list as CapabilitiesOption[]) {
      if (entry.key === key) return entry;
    }
  }
  return undefined;
}

/** The allowed values of the first entry with ``key`` (enum options). */
export function optionValues(caps: Capabilities, key: string): unknown[] {
  return findOption(caps, key)?.values ?? [];
}

/**
 * For enum categories with one entry per value (e.g. ``dialogue_engines``),
 * returns the entry describing ``value``; falls back to the first entry.
 */
export function optionForValue(
  caps: Capabilities,
  category: CapabilityCategory,
  key: string,
  value: unknown,
): CapabilitiesOption | undefined {
  const entries = categoryOptions(caps, category).filter(
    (entry) => entry.key === key,
  );
  return entries.find((entry) => entry.value === value) ?? entries[0];
}

/**
 * The catalog entry describing one specific enum value (key AND value), across
 * every category. Used by the help balloon to show the selected option's own
 * guidance for enum controls (``dialogue_engine``, ``clip_route``, ``backend``,
 * ``subtitle_style``), which ship one entry per value.
 */
export function findValueOption(
  caps: Capabilities,
  key: string,
  value: unknown,
): CapabilitiesOption | undefined {
  for (const category of Object.keys(caps) as Array<keyof Capabilities>) {
    const list = caps[category];
    if (!Array.isArray(list)) continue;
    for (const entry of list as CapabilitiesOption[]) {
      if (entry.key === key && entry.value === value) return entry;
    }
  }
  return undefined;
}

/** Distinct values of an enum key (preserves catalog order). */
export function uniqueValues(caps: Capabilities, key: string): unknown[] {
  const seen = new Set<unknown>();
  const out: unknown[] = [];
  for (const category of Object.keys(caps) as Array<keyof Capabilities>) {
    const list = caps[category];
    if (!Array.isArray(list)) continue;
    for (const entry of list as CapabilitiesOption[]) {
      if (entry.key !== key) continue;
      if (entry.value !== undefined && !seen.has(entry.value)) {
        seen.add(entry.value);
        out.push(entry.value);
      }
      for (const value of entry.values ?? []) {
        if (!seen.has(value)) {
          seen.add(value);
          out.push(value);
        }
      }
    }
  }
  return out;
}

export function workflowInstalled(
  caps: Capabilities | null,
  name: string,
): boolean | null {
  if (!caps) return null;
  const report = caps.workflows?.[name] as { installed?: boolean } | undefined;
  return report?.installed ?? null;
}
