/** Dashboard: every episode with its pipeline summary + the creation form. */

import { useCallback, useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { Clapperboard, Plus, TriangleAlert } from "lucide-react";

import {
  createProject,
  createProjectFromVideo,
  listProjects,
  type CreateProjectBody,
  type FromVideoBody,
} from "../api/client";
import {
  Badge,
  Btn,
  Card,
  Empty,
  ErrorNote,
  Field,
  NumberInput,
  Select,
  TextArea,
  TextInput,
  Toggle,
} from "../components/ui";
import { LabeledTip } from "../components/HelpTip";
import { useJobs } from "../context/JobsContext";
import { optionValues, uniqueValues } from "../lib/capabilities";
import { useCapabilities } from "../lib/useCapabilities";
import { cn, msg } from "../lib/utils";
import type {
  ProjectRow,
  ProjectRowError,
  StatusCounts,
} from "../types/studio";

interface CreateForm {
  idea: string;
  lang: string;
  duration: string;
  slug: string;
  style: string;
  aspect: string;
  subtitle_lang: string;
  grade_preset: string;
  subtitle_style: string;
  show_hook: boolean;
  letterbox: boolean;
  tiktok_frame: boolean;
  color_atmosphere: string;
  style_bible: string;
  dialogue_engine: string;
}

const INITIAL_FORM: CreateForm = {
  idea: "",
  lang: "en",
  duration: "30",
  slug: "",
  style: "story",
  aspect: "9:16",
  subtitle_lang: "",
  grade_preset: "none",
  subtitle_style: "karaoke",
  show_hook: true,
  letterbox: false,
  tiktok_frame: false,
  color_atmosphere: "",
  style_bible: "",
  dialogue_engine: "tts",
};

interface VideoForm {
  source: string;
  idea: string;
  slug: string;
  start: string;
  end: string;
  lang: string;
  subtitle_lang: string;
  aspect: string;
  style: string;
  strict_v2v: boolean;
  /** "" = auto-route, "true" = force Gemini, "false" = force local. */
  use_gemini: string;
  plan_json: string;
  grade_preset: string;
  subtitle_style: string;
  show_hook: boolean;
  letterbox: boolean;
  tiktok_frame: boolean;
  color_atmosphere: string;
  style_bible: string;
}

const INITIAL_VIDEO_FORM: VideoForm = {
  source: "",
  idea: "",
  slug: "",
  start: "",
  end: "",
  lang: "ja",
  subtitle_lang: "",
  aspect: "9:16",
  style: "story",
  strict_v2v: false,
  use_gemini: "",
  plan_json: "",
  grade_preset: "none",
  subtitle_style: "karaoke",
  show_hook: true,
  letterbox: false,
  tiktok_frame: false,
  color_atmosphere: "",
  style_bible: "",
};

function progress(counts: StatusCounts | undefined, total: number): string {
  if (!counts) return `0/${total}`;
  const done = (counts.rendered ?? 0) + (counts.approved ?? 0);
  const redo = counts.needs_redo ?? 0;
  return redo > 0 ? `${done}/${total} · ${redo} redo` : `${done}/${total}`;
}

function ProjectCard({ row }: { row: ProjectRow }) {
  const total = row.scene_count;
  return (
    <Link
      to={`/p/${row.project_id}/cast`}
      className="group block overflow-hidden rounded-lg border border-studio-border bg-studio-surface transition-colors hover:border-indigo-500/50"
    >
      <div className="flex h-28 items-center justify-center overflow-hidden bg-studio-raised">
        {row.thumbnail_url ? (
          <img
            src={row.thumbnail_url}
            alt={row.title}
            className="h-full w-full object-cover object-top"
            loading="lazy"
          />
        ) : (
          <Clapperboard className="h-8 w-8 text-studio-border-strong" />
        )}
      </div>
      <div className="space-y-2 px-3 py-3">
        <div>
          <p className="truncate text-sm font-semibold text-studio-bright group-hover:text-indigo-300">
            {row.title}
          </p>
          <p className="truncate font-mono text-[10px] text-studio-muted">
            {row.project_id} · {row.language} · {row.aspect_ratio} ·{" "}
            {row.style_mode} · {row.dialogue_engine}
          </p>
        </div>
        <div className="flex flex-wrap gap-1">
          <Badge tone="neutral">IMG {progress(row.image_status, total)}</Badge>
          <Badge tone="neutral">CLIP {progress(row.clip_status, total)}</Badge>
          <Badge tone="neutral">AUD {progress(row.audio_status, total)}</Badge>
          <Badge tone="neutral">FOL {progress(row.foley_status, total)}</Badge>
          {row.has_final_video && <Badge tone="good">FINAL ✓</Badge>}
          {row.tiktok_frame && <Badge tone="accent">9:16 frame</Badge>}
        </div>
      </div>
    </Link>
  );
}

export default function Dashboard() {
  const caps = useCapabilities();
  const { trackJob, doneTick } = useJobs();
  const [rows, setRows] = useState<Array<ProjectRow | ProjectRowError> | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [showForm, setShowForm] = useState(false);
  const [tab, setTab] = useState<"idea" | "video">("idea");
  const [form, setForm] = useState<CreateForm>(INITIAL_FORM);
  const [videoForm, setVideoForm] = useState<VideoForm>(INITIAL_VIDEO_FORM);
  const [submitting, setSubmitting] = useState(false);

  const refreshList = useCallback(() => {
    listProjects()
      .then((response) => {
        setRows(response.projects);
        setError(null);
      })
      .catch((err) => setError(msg(err)));
  }, []);

  useEffect(() => {
    refreshList();
  }, [refreshList]);

  // Auto-refresh the grid after any job (create_episode included).
  const firstTick = useRef(true);
  useEffect(() => {
    if (firstTick.current) {
      firstTick.current = false;
      return;
    }
    refreshList();
  }, [doneTick, refreshList]);

  const set = <K extends keyof CreateForm>(key: K, value: CreateForm[K]) =>
    setForm((prev) => ({ ...prev, [key]: value }));

  const setV = <K extends keyof VideoForm>(key: K, value: VideoForm[K]) =>
    setVideoForm((prev) => ({ ...prev, [key]: value }));

  const submit = () => {
    if (!form.idea.trim()) {
      setError("The idea is required — describe the episode.");
      return;
    }
    const body: CreateProjectBody = {
      idea: form.idea.trim(),
      lang: form.lang,
      duration: Number(form.duration) || 30,
      slug: form.slug.trim() || null,
      style: form.style,
      aspect: form.aspect,
      subtitle_lang: form.subtitle_lang || null,
      grade_preset: form.grade_preset,
      subtitle_style: form.subtitle_style,
      show_hook: form.show_hook,
      letterbox: form.letterbox,
      tiktok_frame: form.tiktok_frame,
      color_atmosphere: form.color_atmosphere,
      style_bible: form.style_bible,
      dialogue_engine: form.dialogue_engine,
      refs_dir: null,
    };
    setSubmitting(true);
    createProject(body)
      .then((record) => {
        setShowForm(false);
        setForm(INITIAL_FORM);
        trackJob(record, { onDone: refreshList });
      })
      .catch((err) => setError(msg(err)))
      .finally(() => setSubmitting(false));
  };

  const submitFromVideo = () => {
    if (!videoForm.source.trim()) {
      setError("The source is required — a URL (yt-dlp) or a local video path.");
      return;
    }
    const body: FromVideoBody = {
      source: videoForm.source.trim(),
      idea: videoForm.idea.trim(),
      slug: videoForm.slug.trim() || null,
      start: videoForm.start.trim() || null,
      end: videoForm.end.trim() || null,
      lang: videoForm.lang,
      subtitle_lang: videoForm.subtitle_lang || null,
      aspect: videoForm.aspect,
      style: videoForm.style,
      strict_v2v: videoForm.strict_v2v,
      use_gemini:
        videoForm.use_gemini === "" ? null : videoForm.use_gemini === "true",
      plan_json: videoForm.plan_json.trim() || null,
      grade_preset: videoForm.grade_preset,
      subtitle_style: videoForm.subtitle_style,
      show_hook: videoForm.show_hook,
      letterbox: videoForm.letterbox,
      tiktok_frame: videoForm.tiktok_frame,
      color_atmosphere: videoForm.color_atmosphere,
      style_bible: videoForm.style_bible,
    };
    setSubmitting(true);
    createProjectFromVideo(body)
      .then((record) => {
        setShowForm(false);
        setVideoForm(INITIAL_VIDEO_FORM);
        trackJob(record, { onDone: refreshList });
      })
      .catch((err) => setError(msg(err)))
      .finally(() => setSubmitting(false));
  };

  const styleOptions = caps ? uniqueValues(caps, "style_mode") : ["story", "trailer"];
  const aspectOptions = caps
    ? optionValues(caps, "aspect_ratio")
    : ["9:16", "16:9"];
  const subtitleStyleOptions = caps
    ? optionValues(caps, "subtitle_style")
    : ["karaoke", "cinema", "none"];
  const engineOptions = caps
    ? uniqueValues(caps, "dialogue_engine")
    : ["tts", "h3_native"];
  const gradeOptions = [
    "none",
    ...(caps ? Object.keys(caps.grade_looks ?? {}) : []),
  ];
  const gradeDescription = caps?.grade_looks?.[form.grade_preset];

  return (
    <div className="space-y-4">
      <div className="flex items-center justify-between gap-3">
        <div>
          <h1 className="text-lg font-bold text-studio-bright">Episodes</h1>
          <p className="text-xs text-studio-muted">
            {rows === null
              ? "Loading projects…"
              : `${rows.filter((row) => !("error" in row)).length} project(s) under projects/`}
          </p>
        </div>
        <Btn onClick={() => setShowForm((prev) => !prev)} busy={submitting && !showForm}>
          <Plus className="h-3.5 w-3.5" />
          {showForm ? "Close" : "New episode"}
        </Btn>
      </div>

      <ErrorNote message={error} />

      {showForm && (
        <Card
          title="New episode"
          subtitle="The Director scaffolds the manifest (LLM call, seconds). Options come from the capability catalog."
        >
          <div className="mb-3 flex gap-1 border-b border-studio-border">
            {(
              [
                ["idea", "From idea"],
                ["video", "From video (YouTube / Local)"],
              ] as const
            ).map(([key, label]) => (
              <button
                key={key}
                type="button"
                onClick={() => setTab(key)}
                className={cn(
                  "-mb-px border-b-2 px-3 py-1.5 text-xs font-medium transition-colors",
                  tab === key
                    ? "border-indigo-500 text-indigo-300"
                    : "border-transparent text-studio-muted hover:text-studio-text",
                )}
              >
                {label}
              </button>
            ))}
          </div>

          {tab === "idea" ? (
            <>
          <div className="grid gap-3 md:grid-cols-2">
            <Field label="Idea" className="md:col-span-2">
              <TextArea
                value={form.idea}
                onChange={(value) => set("idea", value)}
                rows={3}
                placeholder="A dark fantasy reel: a cursed swordsman crosses a burning shrine…"
              />
            </Field>
            <Field label="Narration language">
              <Select
                value={form.lang}
                onChange={(value) => set("lang", value)}
                options={[
                  { value: "en", label: "en — English" },
                  { value: "es", label: "es — Spanish" },
                  { value: "ja", label: "ja — Japanese (hiragana/katakana)" },
                ]}
              />
            </Field>
            <Field
              label={<LabeledTip optionKey="subtitle_language">Subtitle language</LabeledTip>}
              hint="For ja reels: EN or ES audience captions."
            >
              <Select
                value={form.subtitle_lang}
                onChange={(value) => set("subtitle_lang", value)}
                options={[
                  { value: "", label: "auto (from narration)" },
                  { value: "en", label: "en" },
                  { value: "es", label: "es" },
                ]}
              />
            </Field>
            <Field label="Target duration (s)">
              <NumberInput
                value={form.duration === "" ? null : Number(form.duration)}
                onChange={(value) => set("duration", value === null ? "" : String(value))}
                min={10}
                max={120}
                step={5}
              />
            </Field>
            <Field label="Slug (optional)" hint="Folder name under projects/.">
              <TextInput
                value={form.slug}
                onChange={(value) => set("slug", value)}
                placeholder="my_episode"
                className="font-mono"
              />
            </Field>
            <Field
              label={
                <LabeledTip optionKey="style_mode" value={form.style}>
                  Style
                </LabeledTip>
              }
            >
              <Select
                value={form.style}
                onChange={(value) => set("style", value)}
                options={styleOptions.map(String)}
              />
            </Field>
            <Field
              label={
                <LabeledTip optionKey="aspect_ratio" value={form.aspect}>
                  Aspect ratio
                </LabeledTip>
              }
            >
              <Select
                value={form.aspect}
                onChange={(value) => set("aspect", value)}
                options={aspectOptions.map(String)}
              />
            </Field>
            <Field
              label={
                <LabeledTip optionKey="dialogue_engine" value={form.dialogue_engine}>
                  Dialogue engine
                </LabeledTip>
              }
            >
              <Select
                value={form.dialogue_engine}
                onChange={(value) => set("dialogue_engine", value)}
                options={engineOptions.map(String)}
              />
            </Field>
            <Field
              label={<LabeledTip optionKey="grade_preset" value={form.grade_preset}>Grade preset</LabeledTip>}
              hint={gradeDescription}
            >
              <Select
                value={form.grade_preset}
                onChange={(value) => set("grade_preset", value)}
                options={gradeOptions}
              />
            </Field>
            <Field
              label={
                <LabeledTip optionKey="subtitle_style" value={form.subtitle_style}>
                  Subtitle style
                </LabeledTip>
              }
            >
              <Select
                value={form.subtitle_style}
                onChange={(value) => set("subtitle_style", value)}
                options={subtitleStyleOptions.map(String)}
              />
            </Field>
            <Field
              label={<LabeledTip optionKey="color_atmosphere">Color atmosphere</LabeledTip>}
              hint="Global light/color clause stamped into every prompt."
            >
              <TextInput
                value={form.color_atmosphere}
                onChange={(value) => set("color_atmosphere", value)}
                placeholder="warm amber sunset haze, deep teal shadows"
              />
            </Field>
            <Field
              label={<LabeledTip optionKey="style_bible">Style bible</LabeledTip>}
              hint="Bundled bible name or custom .md path (optional)."
            >
              <TextInput
                value={form.style_bible}
                onChange={(value) => set("style_bible", value)}
                placeholder="assets/styles/…"
              />
            </Field>
            <div className="flex flex-wrap gap-4 md:col-span-2">
              <Toggle
                checked={form.show_hook}
                onChange={(value) => set("show_hook", value)}
                label={<LabeledTip optionKey="show_hook">Hook overlay</LabeledTip>}
                hint="First 2.8 s title card."
              />
              <Toggle
                checked={form.letterbox}
                onChange={(value) => set("letterbox", value)}
                label={<LabeledTip optionKey="letterbox">Letterbox</LabeledTip>}
                hint="Anamorphic bars (16:9)."
              />
              <Toggle
                checked={form.tiktok_frame}
                onChange={(value) => set("tiktok_frame", value)}
                label={<LabeledTip optionKey="tiktok_frame">TikTok frame</LabeledTip>}
                hint="Exact platform frame, clean bars."
              />
            </div>
          </div>
            </>
          ) : (
            <>
          <div className="grid gap-3 md:grid-cols-2">
            <Field
              label="Source (URL or local path)"
              className="md:col-span-2"
              hint="http(s) URL (downloaded with yt-dlp) or a local video file path."
            >
              <TextInput
                value={videoForm.source}
                onChange={(value) => setV("source", value)}
                placeholder="https://www.youtube.com/watch?v=… or /home/you/clips/clip.mp4"
                className="font-mono"
              />
            </Field>
            <Field
              label="Idea (optional on the Gemini route)"
              className="md:col-span-2"
              hint="Creative brief for the live-action adaptation; the Gemini director can infer it from the video."
            >
              <TextArea
                value={videoForm.idea}
                onChange={(value) => setV("idea", value)}
                rows={2}
                placeholder="A dark fantasy reel: the source video becomes a 35mm live-action adaptation…"
              />
            </Field>
            <Field label="Slug (optional)" hint="Folder name under projects/.">
              <TextInput
                value={videoForm.slug}
                onChange={(value) => setV("slug", value)}
                placeholder="my_adaptation"
                className="font-mono"
              />
            </Field>
            <Field label="Director route" hint="Auto uses the Gemini director when GEMINI_API_KEY is set.">
              <Select
                value={videoForm.use_gemini}
                onChange={(value) => setV("use_gemini", value)}
                options={[
                  { value: "", label: "auto (Gemini if key set)" },
                  { value: "true", label: "force Gemini" },
                  { value: "false", label: "force local pipeline" },
                ]}
              />
            </Field>
            <Field label="Start (optional)" hint='URL section bound, e.g. "00:01:30".'>
              <TextInput
                value={videoForm.start}
                onChange={(value) => setV("start", value)}
                placeholder="00:00:00"
                className="font-mono"
              />
            </Field>
            <Field label="End (optional)" hint='URL section bound, e.g. "00:02:00".'>
              <TextInput
                value={videoForm.end}
                onChange={(value) => setV("end", value)}
                placeholder="00:02:00"
                className="font-mono"
              />
            </Field>
            <Field label="Narration language">
              <Select
                value={videoForm.lang}
                onChange={(value) => setV("lang", value)}
                options={[
                  { value: "en", label: "en — English" },
                  { value: "es", label: "es — Spanish" },
                  { value: "ja", label: "ja — Japanese (hiragana/katakana)" },
                ]}
              />
            </Field>
            <Field
              label={<LabeledTip optionKey="subtitle_language">Subtitle language</LabeledTip>}
              hint="For ja reels: EN or ES audience captions."
            >
              <Select
                value={videoForm.subtitle_lang}
                onChange={(value) => setV("subtitle_lang", value)}
                options={[
                  { value: "", label: "auto (from narration)" },
                  { value: "en", label: "en" },
                  { value: "es", label: "es" },
                ]}
              />
            </Field>
            <Field
              label={
                <LabeledTip optionKey="aspect_ratio" value={videoForm.aspect}>
                  Aspect ratio
                </LabeledTip>
              }
            >
              <Select
                value={videoForm.aspect}
                onChange={(value) => setV("aspect", value)}
                options={aspectOptions.map(String)}
              />
            </Field>
            <Field
              label={
                <LabeledTip optionKey="style_mode" value={videoForm.style}>
                  Style
                </LabeledTip>
              }
            >
              <Select
                value={videoForm.style}
                onChange={(value) => setV("style", value)}
                options={styleOptions.map(String)}
              />
            </Field>
            <div className="md:col-span-2">
              <Toggle
                checked={videoForm.strict_v2v}
                onChange={(value) => setV("strict_v2v", value)}
                label={<LabeledTip optionKey="strict_v2v">Strict v2v</LabeledTip>}
                hint="Pin the Bloque 7 frame-first chain (v2v_mode). Off = Live-Action Actor-First route."
              />
            </div>
            <Field
              label="Bring-your-own plan (optional)"
              className="md:col-span-2"
              hint="GeminiVideoPlan JSON or a path to a .json file — skips the Director entirely."
            >
              <TextArea
                value={videoForm.plan_json}
                onChange={(value) => setV("plan_json", value)}
                rows={3}
                placeholder='{"title": …} or assets/plans/plan.json'
                className="font-mono text-[11px]"
              />
            </Field>
            <div className="md:col-span-2">
              <label className="inline-flex cursor-pointer items-center gap-1.5 rounded border border-studio-border-strong bg-studio-raised px-2.5 py-1.5 text-[11px] font-medium text-studio-text hover:border-indigo-500/50 hover:text-studio-bright">
                Load .json plan file
                <input
                  type="file"
                  accept=".json,application/json"
                  className="hidden"
                  onChange={(event) => {
                    const file = event.target.files?.[0];
                    if (file) {
                      file.text().then((text) => setV("plan_json", text));
                    }
                    event.target.value = "";
                  }}
                />
              </label>
            </div>
            <Field
              label={<LabeledTip optionKey="grade_preset" value={videoForm.grade_preset}>Grade preset</LabeledTip>}
              hint={gradeDescription}
            >
              <Select
                value={videoForm.grade_preset}
                onChange={(value) => setV("grade_preset", value)}
                options={gradeOptions}
              />
            </Field>
            <Field
              label={
                <LabeledTip optionKey="subtitle_style" value={videoForm.subtitle_style}>
                  Subtitle style
                </LabeledTip>
              }
            >
              <Select
                value={videoForm.subtitle_style}
                onChange={(value) => setV("subtitle_style", value)}
                options={subtitleStyleOptions.map(String)}
              />
            </Field>
            <Field
              label={<LabeledTip optionKey="color_atmosphere">Color atmosphere</LabeledTip>}
              hint="Global light/color clause stamped into every prompt."
            >
              <TextInput
                value={videoForm.color_atmosphere}
                onChange={(value) => setV("color_atmosphere", value)}
                placeholder="warm amber sunset haze, deep teal shadows"
              />
            </Field>
            <Field
              label={<LabeledTip optionKey="style_bible">Style bible</LabeledTip>}
              hint="Bundled bible name or custom .md path (optional)."
            >
              <TextInput
                value={videoForm.style_bible}
                onChange={(value) => setV("style_bible", value)}
                placeholder="assets/styles/…"
              />
            </Field>
            <div className="flex flex-wrap gap-4 md:col-span-2">
              <Toggle
                checked={videoForm.show_hook}
                onChange={(value) => setV("show_hook", value)}
                label={<LabeledTip optionKey="show_hook">Hook overlay</LabeledTip>}
                hint="First 2.8 s title card."
              />
              <Toggle
                checked={videoForm.letterbox}
                onChange={(value) => setV("letterbox", value)}
                label={<LabeledTip optionKey="letterbox">Letterbox</LabeledTip>}
                hint="Anamorphic bars (16:9)."
              />
              <Toggle
                checked={videoForm.tiktok_frame}
                onChange={(value) => setV("tiktok_frame", value)}
                label={<LabeledTip optionKey="tiktok_frame">TikTok frame</LabeledTip>}
                hint="Exact platform frame, clean bars."
              />
            </div>
          </div>
            </>
          )}
          <div className="mt-3 flex justify-end">
            {tab === "idea" ? (
              <Btn onClick={submit} busy={submitting}>
                Create episode
              </Btn>
            ) : (
              <Btn onClick={submitFromVideo} busy={submitting}>
                Adapt video
              </Btn>
            )}
          </div>
        </Card>
      )}

      {rows === null ? (
        <Empty>Loading projects…</Empty>
      ) : rows.length === 0 ? (
        <Empty>
          No episodes yet — create one with <strong>New episode</strong>.
        </Empty>
      ) : (
        <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-3">
          {rows.map((row) =>
            "error" in row ? (
              <div
                key={row.project_id}
                className="rounded-lg border border-rose-500/40 bg-rose-500/5 px-3 py-3"
              >
                <p className="flex items-center gap-1.5 text-xs font-semibold text-rose-300">
                  <TriangleAlert className="h-3.5 w-3.5" />
                  {row.project_id}
                </p>
                <p className="mt-1 font-mono text-[10px] text-rose-300/80">
                  {row.error}
                </p>
              </div>
            ) : (
              <ProjectCard key={row.project_id} row={row} />
            ),
          )}
        </div>
      )}
    </div>
  );
}


