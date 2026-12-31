/**
 * Scenes: render toolbar (images / clips / best-of-N), per-scene review with
 * keyframe + clip players, best-of-N candidate picking, the full scene edit
 * form (changed fields only) and manual ``needs_redo`` marking.
 */

import { useMemo, useState } from "react";
import { useOutletContext } from "react-router-dom";
import { ChevronDown, ChevronRight, Film, RotateCcw, Wand2 } from "lucide-react";

import {
  jobFoley,
  jobRender,
  jobTts,
  jobUpscale,
  pickCandidate,
  reviseProject,
} from "../api/client";
import {
  Badge,
  Btn,
  Card,
  Empty,
  ErrorNote,
  Field,
  Note,
  NumberInput,
  Select,
  StatusPill,
  TextArea,
  TextInput,
  Toggle,
} from "../components/ui";
import { useJobs } from "../context/JobsContext";
import { LabeledTip } from "../components/HelpTip";
import { uniqueValues } from "../lib/capabilities";
import { useCapabilities } from "../lib/useCapabilities";
import { cn, msg, pad2 } from "../lib/utils";
import type {
  AssetStatus,
  Scene,
} from "../types/studio";
import type { ProjectContextValue } from "./ProjectShell";

const STATUS_FIELDS: Array<{ field: keyof Scene; label: string }> = [
  { field: "image_status", label: "IMG" },
  { field: "clip_status", label: "CLIP" },
  { field: "audio_status", label: "AUD" },
  { field: "foley_status", label: "FOL" },
];

const CAMERA_MOVEMENTS = [
  "static",
  "push_in",
  "pull_out",
  "pan_left",
  "pan_right",
  "tilt_up",
  "orbit",
  "handheld_shake",
];

const SHOT_TYPES = [
  "face_portrait",
  "medium",
  "wide",
  "back_view",
  "silhouette",
  "macro_detail",
  "environment",
];

const SCREEN_DIRECTIONS = [
  "left_to_right",
  "right_to_left",
  "toward_camera",
  "away_from_camera",
  "top_down",
  "static",
];

// ---------------------------------------------------------------------------
// Edit form
// ---------------------------------------------------------------------------

interface SceneForm {
  duration_sec: number;
  narration_text: string;
  subtitle_text: string;
  image_prompt: string;
  negative_prompt: string;
  motion_prompt: string;
  camera_movement: string;
  sfx_cue: string;
  h3_script: string;
  character_refs: string[];
  seed: number | null;
  voice_instruct: string;
  end_image_prompt: string;
  location_id: string;
  screen_direction: string;
  crop_anchor: string;
  trim_start_sec: number;
  trim_end_sec: number;
  clip_route: string;
  chain_last_frame: boolean;
  shot_type: string;
  has_clear_face: string;
  black_lead_sec: number;
  fade_in_sec: number;
  music_volume: number | null;
  impact_text: string;
  continue_from_scene: number | null;
  audio_bleed_sec: number;
}

function toForm(scene: Scene): SceneForm {
  return {
    duration_sec: scene.duration_sec,
    narration_text: scene.narration_text,
    subtitle_text: scene.subtitle_text ?? "",
    image_prompt: scene.image_prompt,
    negative_prompt: scene.negative_prompt,
    motion_prompt: scene.motion_prompt,
    camera_movement: scene.camera_movement,
    sfx_cue: scene.sfx_cue,
    h3_script: scene.h3_script,
    character_refs: [...scene.character_refs],
    seed: scene.seed,
    voice_instruct: scene.voice_instruct ?? "",
    end_image_prompt: scene.end_image_prompt,
    location_id: scene.location_id ?? "",
    screen_direction: scene.screen_direction ?? "",
    crop_anchor: scene.crop_anchor,
    trim_start_sec: scene.trim_start_sec,
    trim_end_sec: scene.trim_end_sec,
    clip_route: scene.clip_route,
    chain_last_frame: scene.chain_last_frame,
    shot_type: scene.shot_type ?? "",
    has_clear_face:
      scene.has_clear_face === null ? "" : scene.has_clear_face ? "true" : "false",
    black_lead_sec: scene.black_lead_sec,
    fade_in_sec: scene.fade_in_sec,
    music_volume: scene.music_volume,
    impact_text: scene.impact_timestamps_sec.join(", "),
    continue_from_scene: scene.continue_from_scene,
    audio_bleed_sec: scene.audio_bleed_sec,
  };
}

function parseImpacts(text: string): number[] {
  return text
    .split(",")
    .map((part) => Number(part.trim()))
    .filter((value) => Number.isFinite(value) && value >= 0);
}

function toUpdates(form: SceneForm, scene: Scene): Record<string, unknown> {
  // Diff against a fresh form built from the LIVE scene, so untouched
  // fields never ship (and never trigger STATUS_TRIGGERS flips).
  const original = toForm(scene);
  const updates: Record<string, unknown> = {};
  const emit = (key: string, sceneValue: unknown, formValue: unknown) => {
    if (JSON.stringify(formValue) !== JSON.stringify(sceneValue)) {
      updates[key] = formValue;
    }
  };
  emit("duration_sec", original.duration_sec, form.duration_sec);
  emit("narration_text", original.narration_text, form.narration_text);
  emit("subtitle_text", scene.subtitle_text, form.subtitle_text === "" ? null : form.subtitle_text);
  emit("image_prompt", original.image_prompt, form.image_prompt);
  emit("negative_prompt", original.negative_prompt, form.negative_prompt);
  emit("motion_prompt", original.motion_prompt, form.motion_prompt);
  emit("camera_movement", original.camera_movement, form.camera_movement);
  emit("sfx_cue", original.sfx_cue, form.sfx_cue);
  emit("h3_script", original.h3_script, form.h3_script);
  emit("character_refs", original.character_refs, form.character_refs);
  emit("seed", original.seed, form.seed);
  emit("voice_instruct", scene.voice_instruct, form.voice_instruct === "" ? null : form.voice_instruct);
  emit("end_image_prompt", original.end_image_prompt, form.end_image_prompt);
  emit("location_id", scene.location_id, form.location_id === "" ? null : form.location_id);
  emit(
    "screen_direction",
    scene.screen_direction,
    form.screen_direction === "" ? null : form.screen_direction,
  );
  emit("crop_anchor", original.crop_anchor, form.crop_anchor);
  emit("trim_start_sec", original.trim_start_sec, form.trim_start_sec);
  emit("trim_end_sec", original.trim_end_sec, form.trim_end_sec);
  emit("clip_route", original.clip_route, form.clip_route);
  emit("chain_last_frame", original.chain_last_frame, form.chain_last_frame);
  emit("shot_type", scene.shot_type, form.shot_type === "" ? null : form.shot_type);
  emit(
    "has_clear_face",
    scene.has_clear_face,
    form.has_clear_face === "" ? null : form.has_clear_face === "true",
  );
  emit("black_lead_sec", original.black_lead_sec, form.black_lead_sec);
  emit("fade_in_sec", original.fade_in_sec, form.fade_in_sec);
  emit("music_volume", scene.music_volume, form.music_volume);
  if (form.impact_text !== original.impact_text) {
    updates.impact_timestamps_sec = parseImpacts(form.impact_text);
  }
  emit("continue_from_scene", original.continue_from_scene, form.continue_from_scene);
  emit("audio_bleed_sec", original.audio_bleed_sec, form.audio_bleed_sec);
  return updates;
}

// ---------------------------------------------------------------------------
// Scene card
// ---------------------------------------------------------------------------

function SceneCard({
  ctx,
  scene,
  expanded,
  onToggle,
}: {
  ctx: ProjectContextValue;
  scene: Scene;
  expanded: boolean;
  onToggle: () => void;
}) {
  const { trackJob } = useJobs();
  const [form, setForm] = useState<SceneForm>(() => toForm(scene));
  const [saving, setSaving] = useState(false);
  const [savedNote, setSavedNote] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [picking, setPicking] = useState<number | null>(null);
  const [rerenderBusy, setRerenderBusy] = useState(false);

  const set = <K extends keyof SceneForm>(key: K, value: SceneForm[K]) =>
    setForm((prev) => ({ ...prev, [key]: value }));

  const candidates = useMemo(() => {
    const prefix = `scene_${pad2(scene.scene_id)}_cand_`;
    return ctx.detail.inventory["02_clips"].candidates
      .filter((name) => name.startsWith(prefix) && !name.endsWith("_meta.json"))
      .map((name) => ({
        name,
        n: Number(name.slice(prefix.length).split(".")[0]),
      }))
      .sort((a, b) => a.n - b.n);
  }, [ctx.detail.inventory, scene.scene_id]);

  const save = async () => {
    const updates = toUpdates(form, scene);
    if (Object.keys(updates).length === 0) {
      setSavedNote("Nothing changed.");
      return;
    }
    setSaving(true);
    setError(null);
    setSavedNote(null);
    try {
      const response = await ctx.patchScene(scene.scene_id, updates);
      if (response) {
        const flipped = response.auto_marked_needs_redo;
        setSavedNote(
          flipped.length > 0
            ? `Saved — marked needs_redo: ${flipped.join(", ")}`
            : "Saved.",
        );
      }
    } catch (err) {
      setError(msg(err));
    } finally {
      setSaving(false);
    }
  };

  const markStatus = async (field: string, status: AssetStatus) => {
    setError(null);
    try {
      await ctx.patchScene(scene.scene_id, { [field]: status });
    } catch (err) {
      setError(msg(err));
    }
  };

  const rerender = async () => {
    setRerenderBusy(true);
    setError(null);
    try {
      trackJob(
        await jobRender(ctx.projectId, {
          stage: "all",
          scene: scene.scene_id,
          force: true,
        }),
      );
    } catch (err) {
      setError(msg(err));
    } finally {
      setRerenderBusy(false);
    }
  };

  const pick = async (n: number) => {
    setPicking(n);
    setError(null);
    try {
      await pickCandidate(ctx.projectId, scene.scene_id, n);
      ctx.refresh();
    } catch (err) {
      setError(msg(err));
    } finally {
      setPicking(null);
    }
  };

  const clipPath = scene.upscaled_clip_path ?? scene.clip_path;
  const locationIds = Object.keys(ctx.detail.manifest.locations);
  const sceneLint = ctx.detail.lint.filter(
    (issue) => issue.scene_id === scene.scene_id,
  );
  const sceneHasError = sceneLint.some((issue) => issue.severity === "error");

  return (
    <div className="rounded-lg border border-studio-border bg-studio-surface">
      <button
        type="button"
        onClick={onToggle}
        className="flex w-full items-center gap-3 px-3 py-2.5 text-left hover:bg-studio-raised/40"
      >
        {expanded ? (
          <ChevronDown className="h-4 w-4 shrink-0 text-studio-muted" />
        ) : (
          <ChevronRight className="h-4 w-4 shrink-0 text-studio-muted" />
        )}
        <span className="font-mono text-xs font-semibold text-studio-bright">
          Scene {pad2(scene.scene_id)}
        </span>
        <span className="font-mono text-[10px] text-studio-muted">
          {scene.duration_sec.toFixed(1)}s
        </span>
        {scene.shot_type && <Badge tone="neutral">{scene.shot_type}</Badge>}
        {scene.clip_route !== "auto" && (
          <Badge tone="accent">{scene.clip_route}</Badge>
        )}
        {sceneLint.length > 0 && (
          <Badge tone={sceneHasError ? "bad" : "warn"}>
            {sceneHasError ? "✕" : "⚠"} {sceneLint.length}
          </Badge>
        )}
        <span className="flex-1" />
        <span className="flex flex-wrap gap-1">
          {STATUS_FIELDS.map(({ field, label }) => (
            <StatusPill
              key={field}
              status={scene[field] as AssetStatus}
              label={label}
            />
          ))}
        </span>
      </button>

      {expanded && (
        <div className="grid gap-4 border-t border-studio-border p-3 lg:grid-cols-[300px_1fr]">
          {/* Media column */}
          <div className="space-y-3">
            {scene.image_path ? (
              <img
                src={`/api/projects/${encodeURIComponent(ctx.projectId)}/files/${scene.image_path}`}
                alt={`scene ${scene.scene_id} keyframe`}
                className="w-full rounded border border-studio-border object-cover"
                loading="lazy"
              />
            ) : (
              <Empty>No keyframe yet</Empty>
            )}
            {clipPath && (
              <video
                src={`/api/projects/${encodeURIComponent(ctx.projectId)}/files/${clipPath}`}
                controls
                preload="metadata"
                className="w-full rounded border border-studio-border"
              />
            )}
            {scene.source_frame_path && (
              <div>
                <p className="mb-1 text-[10px] uppercase tracking-wider text-studio-muted">
                  Source frame (v2v)
                </p>
                <img
                  src={`/api/projects/${encodeURIComponent(ctx.projectId)}/files/${scene.source_frame_path}`}
                  alt="source frame"
                  className="w-full rounded border border-studio-border object-cover"
                  loading="lazy"
                />
              </div>
            )}
            {candidates.length > 0 && (
              <div>
                <p className="mb-1 text-[10px] uppercase tracking-wider text-studio-muted">
                  Best-of-{candidates.length} candidates
                </p>
                <div className="grid grid-cols-2 gap-2">
                  {candidates.map((candidate) => (
                    <div key={candidate.name} className="space-y-1">
                      <video
                        src={`/api/projects/${encodeURIComponent(ctx.projectId)}/files/02_clips/candidates/${candidate.name}`}
                        controls
                        preload="metadata"
                        muted
                        className="w-full rounded border border-studio-border"
                      />
                      <Btn
                        onClick={() => pick(candidate.n)}
                        busy={picking === candidate.n}
                        variant="ghost"
                        className="w-full"
                        title={`Promote candidate ${candidate.n} over the current clip`}
                      >
                        Pick {candidate.n}
                      </Btn>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>

          {/* Form column */}
          <div className="space-y-3">
            {sceneLint.length > 0 && (
              <div
                className={cn(
                  "space-y-1 rounded border px-3 py-2",
                  sceneHasError
                    ? "border-rose-500/40 bg-rose-500/10"
                    : "border-amber-500/40 bg-amber-500/10",
                )}
              >
                <p className="text-[10px] font-semibold uppercase tracking-wider text-studio-muted">
                  Lint
                </p>
                {sceneLint.map((issue, index) => (
                  <p
                    key={`${issue.code}-${index}`}
                    className={cn(
                      "text-[11px] leading-relaxed",
                      issue.severity === "error"
                        ? "text-rose-300"
                        : "text-amber-300",
                    )}
                  >
                    <span className="font-mono font-semibold">
                      {issue.code}
                    </span>
                    {" — "}
                    {issue.message}
                  </p>
                ))}
              </div>
            )}
            <div className="grid gap-2 md:grid-cols-2">
              <Field label="Image prompt" className="md:col-span-2">
                <TextArea
                  value={form.image_prompt}
                  onChange={(value) => set("image_prompt", value)}
                  rows={3}
                />
              </Field>
              <Field label="Negative prompt" className="md:col-span-2">
                <TextArea
                  value={form.negative_prompt}
                  onChange={(value) => set("negative_prompt", value)}
                  rows={2}
                />
              </Field>
              <Field label="Motion prompt" className="md:col-span-2">
                <TextArea
                  value={form.motion_prompt}
                  onChange={(value) => set("motion_prompt", value)}
                  rows={2}
                />
              </Field>
              <Field label="Narration">
                <TextArea
                  value={form.narration_text}
                  onChange={(value) => set("narration_text", value)}
                  rows={2}
                />
              </Field>
              <Field label="Subtitle text" hint="Ja reels: on-screen translation.">
                <TextArea
                  value={form.subtitle_text}
                  onChange={(value) => set("subtitle_text", value)}
                  rows={2}
                />
              </Field>
              <Field
                label={
                  <LabeledTip optionKey="voice_instruct">
                    Voice instruct
                  </LabeledTip>
                }
                hint="Per-scene voice (timbre/pitch)."
              >
                <TextInput
                  value={form.voice_instruct}
                  onChange={(value) => set("voice_instruct", value)}
                />
              </Field>
              <Field label="SFX cue" hint="MMAudio foley prompt.">
                <TextInput value={form.sfx_cue} onChange={(value) => set("sfx_cue", value)} />
              </Field>
              <Field label="H3 script" hint="h3_native dialogue structure.">
                <TextArea
                  value={form.h3_script}
                  onChange={(value) => set("h3_script", value)}
                  rows={2}
                />
              </Field>
              <Field label="End image prompt" hint="fl2va route end frame.">
                <TextInput
                  value={form.end_image_prompt}
                  onChange={(value) => set("end_image_prompt", value)}
                />
              </Field>
            </div>

            <div className="grid grid-cols-2 gap-2 md:grid-cols-4">
              <Field label="Duration (s)">
                <NumberInput
                  value={form.duration_sec}
                  onChange={(value) => set("duration_sec", value ?? scene.duration_sec)}
                  step={0.1}
                  min={0.5}
                  max={30}
                />
              </Field>
              <Field label="Camera">
                <Select
                  value={form.camera_movement}
                  onChange={(value) => set("camera_movement", value)}
                  options={CAMERA_MOVEMENTS}
                />
              </Field>
              <Field label="Shot type">
                <Select
                  value={form.shot_type}
                  onChange={(value) => set("shot_type", value)}
                  options={[{ value: "", label: "— unset —" }, ...SHOT_TYPES]}
                />
              </Field>
              <Field label="Crop anchor">
                <Select
                  value={form.crop_anchor}
                  onChange={(value) => set("crop_anchor", value)}
                  options={["left", "center", "right"]}
                />
              </Field>
              <Field
                label={
                  <LabeledTip optionKey="clip_route" value={form.clip_route}>
                    Clip route
                  </LabeledTip>
                }
              >
                <Select
                  value={form.clip_route}
                  onChange={(value) => set("clip_route", value)}
                  options={["auto", "ref2va", "fl2va"]}
                />
              </Field>
              <Field label="Location">
                <Select
                  value={form.location_id}
                  onChange={(value) => set("location_id", value)}
                  options={[
                    { value: "", label: "— none —" },
                    ...locationIds,
                  ]}
                />
              </Field>
              <Field label="Screen direction">
                <Select
                  value={form.screen_direction}
                  onChange={(value) => set("screen_direction", value)}
                  options={[
                    { value: "", label: "— unset —" },
                    ...SCREEN_DIRECTIONS,
                  ]}
                />
              </Field>
              <Field label="Clear face">
                <Select
                  value={form.has_clear_face}
                  onChange={(value) => set("has_clear_face", value)}
                  options={[
                    { value: "", label: "— unset —" },
                    { value: "true", label: "yes" },
                    { value: "false", label: "no" },
                  ]}
                />
              </Field>
              <Field label="Seed" hint="null = random per render.">
                <NumberInput value={form.seed} onChange={(value) => set("seed", value)} />
              </Field>
              <Field
                label={
                  <LabeledTip optionKey="trim_start_sec">
                    Trim start (s)
                  </LabeledTip>
                }
              >
                <NumberInput
                  value={form.trim_start_sec}
                  onChange={(value) => set("trim_start_sec", value ?? 0)}
                  step={0.1}
                  min={0}
                />
              </Field>
              <Field
                label={
                  <LabeledTip optionKey="trim_end_sec">Trim end (s)</LabeledTip>
                }
              >
                <NumberInput
                  value={form.trim_end_sec}
                  onChange={(value) => set("trim_end_sec", value ?? 0)}
                  step={0.1}
                  min={0}
                />
              </Field>
              <Field label="Continue from scene">
                <NumberInput
                  value={form.continue_from_scene}
                  onChange={(value) => set("continue_from_scene", value)}
                  min={1}
                />
              </Field>
              <Field
                label={
                  <LabeledTip optionKey="black_lead_sec">
                    Black lead (s)
                  </LabeledTip>
                }
              >
                <NumberInput
                  value={form.black_lead_sec}
                  onChange={(value) => set("black_lead_sec", value ?? 0)}
                  step={0.1}
                  min={0}
                />
              </Field>
              <Field
                label={
                  <LabeledTip optionKey="fade_in_sec">Fade in (s)</LabeledTip>
                }
              >
                <NumberInput
                  value={form.fade_in_sec}
                  onChange={(value) => set("fade_in_sec", value ?? 0)}
                  step={0.1}
                  min={0}
                />
              </Field>
              <Field label="Audio bleed (s)">
                <NumberInput
                  value={form.audio_bleed_sec}
                  onChange={(value) => set("audio_bleed_sec", value ?? 0)}
                  step={0.1}
                  min={0}
                />
              </Field>
              <Field
                label={
                  <LabeledTip optionKey="music_volume">
                    Music volume
                  </LabeledTip>
                }
                hint="null = inherit assembly bed."
              >
                <NumberInput
                  value={form.music_volume}
                  onChange={(value) => set("music_volume", value)}
                  step={0.05}
                  min={0}
                  max={1}
                />
              </Field>
              <Field
                label={
                  <LabeledTip optionKey="impact_timestamps_sec">
                    Impact timestamps (s)
                  </LabeledTip>
                }
                hint="comma separated"
                className="col-span-2"
              >
                <TextInput
                  value={form.impact_text}
                  onChange={(value) => set("impact_text", value)}
                  className="font-mono"
                  placeholder="1.2, 3.8"
                />
              </Field>
            </div>

            <div className="grid gap-2 md:grid-cols-2">
              <div>
                <p className="mb-1 text-[11px] font-medium uppercase tracking-wider text-studio-muted">
                  Character refs
                </p>
                <div className="flex flex-wrap gap-1">
                  {ctx.detail.manifest.characters.map((name) => {
                    const slug = name
                      .trim()
                      .toLowerCase()
                      .replace(/[^a-z0-9]+/g, "_")
                      .replace(/^_+|_+$/g, "");
                    const active = form.character_refs.includes(slug);
                    return (
                      <button
                        key={slug}
                        type="button"
                        onClick={() =>
                          set(
                            "character_refs",
                            active
                              ? form.character_refs.filter((ref) => ref !== slug)
                              : [...form.character_refs, slug],
                          )
                        }
                        className={cn(
                          "rounded border px-2 py-1 font-mono text-[10px]",
                          active
                            ? "border-cyan-500/50 bg-cyan-500/10 text-cyan-300"
                            : "border-studio-border bg-studio-raised text-studio-muted hover:text-studio-text",
                        )}
                      >
                        {slug}
                      </button>
                    );
                  })}
                </div>
              </div>
              <div className="space-y-1">
                <Toggle
                  checked={form.chain_last_frame}
                  onChange={(value) => set("chain_last_frame", value)}
                  label={
                    <LabeledTip optionKey="chain_last_frame">
                      Chain last frame
                    </LabeledTip>
                  }
                  hint="Feed the previous clip's last frame as reference."
                />
                {typeof scene.damage_state === "object" &&
                  Object.keys(scene.damage_state).length > 0 && (
                    <p className="font-mono text-[10px] text-studio-muted">
                      damage: {JSON.stringify(scene.damage_state)}
                    </p>
                  )}
              </div>
            </div>

            {/* Status controls */}
            <div className="rounded border border-studio-border bg-studio-raised/50 p-2">
              <p className="mb-1.5 text-[10px] uppercase tracking-wider text-studio-muted">
                Asset status
              </p>
              <div className="flex flex-wrap gap-3">
                {STATUS_FIELDS.map(({ field, label }) => (
                  <span key={field} className="flex items-center gap-1">
                    <span className="font-mono text-[10px] text-studio-muted">{label}</span>
                    <Btn
                      variant="danger"
                      className="px-1.5 py-0.5 text-[10px]"
                      onClick={() => markStatus(field, "needs_redo")}
                      title={`Mark ${label} as needs_redo`}
                    >
                      redo
                    </Btn>
                    <Btn
                      variant="ghost"
                      className="px-1.5 py-0.5 text-[10px]"
                      onClick={() => markStatus(field, "pending")}
                      title={`Reset ${label} to pending`}
                    >
                      pending
                    </Btn>
                  </span>
                ))}
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-2 border-t border-studio-border pt-2">
              <Btn onClick={save} busy={saving}>
                Save changes
              </Btn>
              <Btn onClick={rerender} busy={rerenderBusy} variant="accent" title="Re-render this scene (force)">
                <RotateCcw className="h-3.5 w-3.5" />
                Re-render scene
              </Btn>
              {savedNote && <span className="text-[11px] text-emerald-300">{savedNote}</span>}
            </div>
            {error && <ErrorNote message={error} />}
          </div>
        </div>
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------
// View
// ---------------------------------------------------------------------------

export default function ScenesView() {
  const ctx = useOutletContext<ProjectContextValue>();
  const caps = useCapabilities();
  const { trackJob } = useJobs();
  const scenes = ctx.detail.manifest.scenes;

  const [stage, setStage] = useState("all");
  const [sceneId, setSceneId] = useState("");
  const [backend, setBackend] = useState("auto");
  const [candidates, setCandidates] = useState("1");
  const [force, setForce] = useState(false);
  const [hq, setHq] = useState(true);
  const [supervise, setSupervise] = useState(false);
  const [upscaleMode, setUpscaleMode] = useState("auto");
  const [feedback, setFeedback] = useState("");
  const [expanded, setExpanded] = useState<number | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const backendOptions = useMemo(() => {
    const values = caps ? uniqueValues(caps, "backend").map(String) : [];
    return ["auto", ...values.filter((value) => value !== "auto")];
  }, [caps]);

  const run = async (
    label: string,
    action: () => Promise<import("../types/studio").JobRecord>,
  ) => {
    setBusy(label);
    setError(null);
    try {
      trackJob(await action());
    } catch (err) {
      setError(msg(err));
    } finally {
      setBusy(null);
    }
  };

  const sceneArg = sceneId === "" ? null : Number(sceneId);

  return (
    <div className="space-y-4">
      <Card
        title="Render"
        subtitle="Keyframes (Qwen Edit / Z-Image) and clips (Wan / H3). One GPU job at a time."
      >
        <div className="grid grid-cols-2 gap-2 md:grid-cols-4 lg:grid-cols-8">
          <Field label="Stage">
            <Select
              value={stage}
              onChange={setStage}
              options={[
                { value: "all", label: "all" },
                { value: "images", label: "images" },
                { value: "clips", label: "clips" },
              ]}
            />
          </Field>
          <Field label="Scene">
            <Select
              value={sceneId}
              onChange={setSceneId}
              options={[
                { value: "", label: "all scenes" },
                ...scenes.map((scene) => ({
                  value: String(scene.scene_id),
                  label: pad2(scene.scene_id),
                })),
              ]}
            />
          </Field>
          <Field
            label={
              <LabeledTip optionKey="backend" value={backend}>
                Video backend
              </LabeledTip>
            }
          >
            <Select value={backend} onChange={setBackend} options={backendOptions} />
          </Field>
          <Field
            label={<LabeledTip optionKey="candidates">Candidates</LabeledTip>}
            hint="Best-of-N (1-5)."
          >
            <NumberInput
              value={Number(candidates)}
              onChange={(value) => setCandidates(String(value ?? 1))}
              min={1}
              max={5}
            />
          </Field>
          <Field label="Upscale">
            <Select
              value={upscaleMode}
              onChange={setUpscaleMode}
              options={[
                { value: "auto", label: "auto" },
                { value: "true", label: "yes" },
                { value: "false", label: "no" },
              ]}
            />
          </Field>
          <div className="col-span-2 flex flex-wrap items-center gap-3 md:col-span-4 lg:col-span-3">
            <Toggle checked={force} onChange={setForce} label="Force" hint="Re-render even if done." />
            <Toggle
              checked={hq}
              onChange={setHq}
              label={<LabeledTip optionKey="hq">HQ</LabeledTip>}
              hint="20 steps, CFG 3.5."
            />
            <Toggle
              checked={supervise}
              onChange={setSupervise}
              label={<LabeledTip optionKey="supervise">Clip QA</LabeledTip>}
            />
          </div>
        </div>
        <div className="mt-3 flex flex-wrap gap-2">
          <Btn
            onClick={() =>
              run("render", () =>
                jobRender(ctx.projectId, {
                  stage,
                  scene: sceneArg,
                  force,
                  hq,
                  supervise,
                  video_backend: backend,
                  candidates: Number(candidates) || 1,
                  upscale:
                    upscaleMode === "auto" ? null : upscaleMode === "true",
                }),
              )
            }
            busy={busy === "render"}
          >
            <Film className="h-3.5 w-3.5" />
            Render
          </Btn>
          <Btn
            onClick={() =>
              run("upscale", () =>
                jobUpscale(ctx.projectId, { scene: sceneArg, force }),
              )
            }
            busy={busy === "upscale"}
            variant="ghost"
          >
            Upscale x2
          </Btn>
          <Btn
            onClick={() => run("tts", () => jobTts(ctx.projectId, { scene: sceneArg, force }))}
            busy={busy === "tts"}
            variant="ghost"
          >
            TTS
          </Btn>
          <Btn
            onClick={() =>
              run("foley", () => jobFoley(ctx.projectId, { scene: sceneArg, force }))
            }
            busy={busy === "foley"}
            variant="ghost"
          >
            Foley
          </Btn>
        </div>
      </Card>

      <Card
        title="Director revise"
        subtitle="Feedback loop: the Director rewrites only what you complain about (strict JSON patch)."
      >
        <div className="flex flex-wrap items-end gap-2">
          <Field label="Feedback" className="min-w-64 flex-1">
            <TextArea
              value={feedback}
              onChange={setFeedback}
              rows={2}
              placeholder='e.g. "scene 3 is too dark; make the sword glow cyan"'
            />
          </Field>
          <Field label="Only scenes" className="w-32">
            <Select
              value={sceneId}
              onChange={setSceneId}
              options={[
                { value: "", label: "all" },
                ...scenes.map((scene) => ({
                  value: String(scene.scene_id),
                  label: pad2(scene.scene_id),
                })),
              ]}
            />
          </Field>
          <Btn
            onClick={() =>
              run("revise", () =>
                reviseProject(
                  ctx.projectId,
                  feedback,
                  sceneId === "" ? null : [Number(sceneId)],
                ),
              )
            }
            disabled={!feedback.trim()}
            busy={busy === "revise"}
            variant="accent"
          >
            <Wand2 className="h-3.5 w-3.5" />
            Send to Director
          </Btn>
        </div>
      </Card>

      <div className="space-y-2">
        {scenes.length === 0 ? (
          <Empty>No scenes yet.</Empty>
        ) : (
          scenes.map((scene) => (
            <SceneCard
              key={scene.scene_id}
              ctx={ctx}
              scene={scene}
              expanded={expanded === scene.scene_id}
              onToggle={() =>
                setExpanded((prev) =>
                  prev === scene.scene_id ? null : scene.scene_id,
                )
              }
            />
          ))
        )}
      </div>

      {error && <ErrorNote message={error} />}
      <Note>
        Editing a content field auto-marks the affected asset{" "}
        <span className="font-mono">needs_redo</span> (keyframe → clip cascade).
        Use the status buttons to override by hand.
      </Note>
    </div>
  );
}
