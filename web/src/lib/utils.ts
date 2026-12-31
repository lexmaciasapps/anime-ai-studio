/** Small shared helpers (UI copy is English by project convention). */

export function cn(...parts: Array<string | false | null | undefined>): string {
  return parts.filter(Boolean).join(" ");
}

/** Mirrors ``studio.schemas.slugify_name`` so UI slugs match manifest keys. */
export function slugifyName(name: string): string {
  return name
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "_")
    .replace(/^_+|_+$/g, "");
}

export function pad2(n: number): string {
  return String(n).padStart(2, "0");
}

export function msg(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

export function fmtClock(epochSeconds: number): string {
  return new Date(epochSeconds * 1000).toLocaleTimeString([], {
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
}

export function fmtAgo(epochSeconds: number): string {
  const seconds = Math.max(0, Math.round(Date.now() / 1000 - epochSeconds));
  if (seconds < 60) return `${seconds}s ago`;
  const minutes = Math.floor(seconds / 60);
  if (minutes < 60) return `${minutes}m ago`;
  const hours = Math.floor(minutes / 60);
  return `${hours}h ago`;
}

const KIND_LABELS: Record<string, string> = {
  create_episode: "Create episode",
  revise: "Director revise",
  refs: "Fetch refs",
  cast: "Cast portraits",
  render: "Render",
  render_images: "Render keyframes",
  render_clips: "Render clips",
  upscale: "Upscale x2",
  tts: "Narration TTS",
  foley: "Foley",
  music: "ACE-Step music",
  subtitles: "Subtitles",
  assemble: "Assemble draft",
  build: "Full build",
  continuum: "H3 Continuum",
  previs: "Pre-vis 3D",
  supervise: "Clip QA",
  upload_tiktok: "TikTok draft upload",
  upload_youtube: "YouTube upload",
};

export function jobKindLabel(kind: string): string {
  return KIND_LABELS[kind] ?? kind;
}

/** One-line human summary of a job's params (scene / stage / best-of-N). */
export function jobParamsSummary(params: Record<string, unknown>): string {
  const parts: string[] = [];
  const scene = params.scene;
  if (typeof scene === "number") parts.push(`scene ${pad2(scene)}`);
  const stage = params.stage;
  if (typeof stage === "string" && stage !== "all") parts.push(stage);
  const candidates = params.candidates;
  if (typeof candidates === "number" && candidates > 1) {
    parts.push(`best-of-${candidates}`);
  }
  const character = params.character;
  if (typeof character === "string" && character) parts.push(character);
  return parts.join(" · ");
}