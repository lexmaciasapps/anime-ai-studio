/**
 * Output & Publish: validate, assemble/build/continuum/previs panels, the
 * final reel player, publishing metadata (caption / hashtags / CTA) and the
 * TikTok + YouTube draft uploads. Publishing itself is always manual.
 */

import { useEffect, useMemo, useState } from "react";
import { useOutletContext } from "react-router-dom";
import {
  Boxes,
  ClipboardCopy,
  Film,
  Hammer,
  MonitorPlay,
  ShieldCheck,
  Upload,
} from "lucide-react";

import {
  fileUrl,
  jobAssemble,
  jobBuild,
  jobContinuum,
  jobPrevis,
  jobUploadTikTok,
  jobUploadYouTube,
  validateProject,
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
  TextArea,
  TextInput,
  Toggle,
} from "../components/ui";
import { LabeledTip } from "../components/HelpTip";
import { useJobs } from "../context/JobsContext";
import { workflowInstalled } from "../lib/capabilities";
import { useCapabilities } from "../lib/useCapabilities";
import { msg } from "../lib/utils";
import type { JobRecord, ValidateResponse } from "../types/studio";
import type { ProjectContextValue } from "./ProjectShell";

// ---------------------------------------------------------------------------
// Validate
// ---------------------------------------------------------------------------

function ValidateCard({ ctx }: { ctx: ProjectContextValue }) {
  const [result, setResult] = useState<ValidateResponse | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const run = async () => {
    setBusy(true);
    setError(null);
    try {
      setResult(await validateProject(ctx.projectId));
    } catch (err) {
      setError(msg(err));
    } finally {
      setBusy(false);
    }
  };

  return (
    <Card
      title="Validate"
      subtitle="CPU-only contract check — run it before spending GPU minutes."
      actions={
        <Btn onClick={run} busy={busy} variant="ghost">
          <ShieldCheck className="h-3.5 w-3.5" />
          Validate now
        </Btn>
      }
    >
      {result === null ? (
        <Note>
          Latest lint from the manifest:{" "}
          {ctx.detail.lint.length === 0
            ? "clean."
            : `${ctx.detail.lint.filter((i) => i.severity === "error").length} error(s), ${ctx.detail.lint.filter((i) => i.severity === "warning").length} warning(s) — see the header badges.`}
        </Note>
      ) : (
        <div className="space-y-2">
          <p className="text-xs">
            {result.valid ? (
              <span className="text-emerald-300">
                valid ✓ ({result.scene_count} scenes)
              </span>
            ) : (
              <span className="text-rose-300">
                {result.errors.length} error(s) — fix before rendering
              </span>
            )}
          </p>
          {[...result.errors, ...result.warnings].map((issue, index) => (
            <p
              key={`${issue.code}-${index}`}
              className={
                issue.severity === "error"
                  ? "rounded border border-rose-500/40 bg-rose-500/10 px-2 py-1 font-mono text-[11px] text-rose-300"
                  : "rounded border border-amber-500/30 bg-amber-500/10 px-2 py-1 font-mono text-[11px] text-amber-200"
              }
            >
              [{issue.severity}] {issue.code}
              {issue.scene_id !== null ? ` · scene ${issue.scene_id}` : ""}:{" "}
              {issue.message}
            </p>
          ))}
        </div>
      )}
      {error && <ErrorNote message={error} />}
    </Card>
  );
}

// ---------------------------------------------------------------------------
// Assemble
// ---------------------------------------------------------------------------

function AssembleCard({ ctx }: { ctx: ProjectContextValue }) {
  const { detail } = ctx;
  const manifest = detail.manifest;
  const { trackJob } = useJobs();

  const [music, setMusic] = useState<string>(manifest.music_path ?? "");
  const [noMusic, setNoMusic] = useState(false);
  const [cinemaGrade, setCinemaGrade] = useState(true);
  const [fastNvenc, setFastNvenc] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const beds = detail.inventory["00_music"];
  const musicOptions = useMemo(() => {
    const values = new Set<string>();
    if (manifest.music_path) values.add(manifest.music_path);
    for (const bed of beds) values.add(bed);
    return [{ value: "", label: "project default (manifest.music_path)" }, ...Array.from(values, (value) => ({ value, label: value }))];
  }, [manifest.music_path, beds]);

  const run = async () => {
    setBusy(true);
    setError(null);
    try {
      trackJob(
        await jobAssemble(ctx.projectId, {
          music: music || null,
          no_music: noMusic,
          cinema_grade: cinemaGrade,
          fast_nvenc: fastNvenc,
        }),
      );
    } catch (err) {
      setError(msg(err));
    } finally {
      setBusy(false);
    }
  };

  return (
    <Card
      title="Assemble"
      subtitle="FFmpeg studio mix: ducking + loudnorm -14 LUFS + grade + subtitle burn → 05_output/draft.mp4."
    >
      <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-4">
        <Field label="Music bed" hint="Overrides the manifest bed for this run." className="xl:col-span-2">
          <Select value={music} onChange={setMusic} options={musicOptions} />
        </Field>
        <Field
          label={<LabeledTip optionKey="grade_preset" value={manifest.grade_preset}>Grade</LabeledTip>}
          hint="From the manifest (Music & Look tab)."
        >
          <TextInput value={manifest.grade_preset} onChange={() => undefined} className="font-mono" />
        </Field>
        <div className="flex flex-wrap items-center gap-4">
          <Toggle
            checked={noMusic}
            onChange={setNoMusic}
            label={<LabeledTip optionKey="no_music">No music</LabeledTip>}
            hint="Voice + foley only."
          />
          <Toggle
            checked={cinemaGrade}
            onChange={setCinemaGrade}
            label={<LabeledTip optionKey="cinema_grade">35mm grade</LabeledTip>}
          />
          <Toggle
            checked={fastNvenc}
            onChange={setFastNvenc}
            label={<LabeledTip optionKey="fast_nvenc">fast NVENC</LabeledTip>}
            hint="h264_nvenc with libx264 fallback."
          />
        </div>
      </div>
      <div className="mt-3">
        <Btn onClick={run} busy={busy} variant="accent">
          <Film className="h-3.5 w-3.5" />
          Assemble draft
        </Btn>
      </div>
      {error && <ErrorNote message={error} />}
    </Card>
  );
}

// ---------------------------------------------------------------------------
// Build (full pipeline)
// ---------------------------------------------------------------------------

function BuildCard({ ctx }: { ctx: ProjectContextValue }) {
  const { trackJob } = useJobs();

  const [stageAll, setStageAll] = useState(false);
  const [hq, setHq] = useState(true);
  const [cinemaGrade, setCinemaGrade] = useState(true);
  const [fastNvenc, setFastNvenc] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const run = async () => {
    setBusy(true);
    setError(null);
    try {
      trackJob(
        await jobBuild(ctx.projectId, {
          stage_all: stageAll,
          hq,
          cinema_grade: cinemaGrade,
          fast_nvenc: fastNvenc,
        }),
      );
    } catch (err) {
      setError(msg(err));
    } finally {
      setBusy(false);
    }
  };

  return (
    <Card
      title="Build — end to end"
      subtitle="render → foley → music → tts → subtitles → assemble, everything pending in order."
    >
      <div className="flex flex-wrap items-center gap-4">
        <Toggle checked={stageAll} onChange={setStageAll} label="--stage-all" hint="Force full re-processing of every scene." />
        <Toggle
          checked={hq}
          onChange={setHq}
          label={<LabeledTip optionKey="hq">HQ</LabeledTip>}
          hint="20 steps / CFG 3.5, 720×1280."
        />
        <Toggle
          checked={cinemaGrade}
          onChange={setCinemaGrade}
          label={<LabeledTip optionKey="cinema_grade">35mm grade</LabeledTip>}
        />
        <Toggle
          checked={fastNvenc}
          onChange={setFastNvenc}
          label={<LabeledTip optionKey="fast_nvenc">fast NVENC</LabeledTip>}
        />
        <Btn onClick={run} busy={busy}>
          <Hammer className="h-3.5 w-3.5" />
          Build reel
        </Btn>
      </div>
      {error && <ErrorNote message={error} />}
    </Card>
  );
}

// ---------------------------------------------------------------------------
// Continuum + Previs
// ---------------------------------------------------------------------------

function ContinuumCard({ ctx }: { ctx: ProjectContextValue }) {
  const caps = useCapabilities();
  const { trackJob } = useJobs();

  const [model, setModel] = useState("fasth3");
  const [seed, setSeed] = useState<number | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const installed = workflowInstalled(caps, "minimax_h3_continuum");

  const run = async () => {
    setBusy(true);
    setError(null);
    try {
      trackJob(await jobContinuum(ctx.projectId, { model, seed }));
    } catch (err) {
      setError(msg(err));
    } finally {
      setBusy(false);
    }
  };

  return (
    <Card
      title="H3 Continuum EZ"
      subtitle="One long timeline with native stereo audio — no per-scene cut assembly."
      actions={
        installed === false ? (
          <Badge tone="bad">continuum workflow missing</Badge>
        ) : (
          <Badge tone="neutral">H3 Continuum ready</Badge>
        )
      }
    >
      <div className="grid gap-3 md:grid-cols-3">
        <Field label="Model" hint="fasth3 = faster draft; prism = higher quality.">
          <Select
            value={model}
            onChange={setModel}
            options={[
              { value: "fasth3", label: "fasth3" },
              { value: "prism", label: "prism" },
            ]}
          />
        </Field>
        <Field label="Seed" hint="null = random.">
          <NumberInput value={seed} onChange={setSeed} />
        </Field>
        <div className="flex items-end">
          <Btn onClick={run} busy={busy} disabled={installed === false} variant="accent">
            <Boxes className="h-3.5 w-3.5" />
            Render continuum
          </Btn>
        </div>
      </div>
      {error && <ErrorNote message={error} />}
    </Card>
  );
}

function PrevisCard({ ctx }: { ctx: ProjectContextValue }) {
  const { trackJob } = useJobs();

  const [applyPrompts, setApplyPrompts] = useState(true);
  const [force, setForce] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const run = async () => {
    setBusy(true);
    setError(null);
    try {
      trackJob(await jobPrevis(ctx.projectId, { apply_prompts: applyPrompts, force }));
    } catch (err) {
      setError(msg(err));
    } finally {
      setBusy(false);
    }
  };

  return (
    <Card
      title="Pre-vis 3D"
      subtitle="Depth + blocking passes per scene to check framing before the GPU render."
    >
      <div className="flex flex-wrap items-center gap-4">
        <Toggle
          checked={applyPrompts}
          onChange={setApplyPrompts}
          label="Apply prompts"
          hint="Stamp previs results back into the manifest."
        />
        <Toggle checked={force} onChange={setForce} label="Force" />
        <Btn onClick={run} busy={busy} variant="ghost">
          <MonitorPlay className="h-3.5 w-3.5" />
          Run pre-vis
        </Btn>
      </div>
      {error && <ErrorNote message={error} />}
    </Card>
  );
}

// ---------------------------------------------------------------------------
// Final reel + publishing metadata
// ---------------------------------------------------------------------------

function FinalReelCard({ ctx }: { ctx: ProjectContextValue }) {
  const { detail } = ctx;
  const manifest = detail.manifest;
  const outputs = detail.inventory["05_output"];

  return (
    <Card
      title="Final reel"
      subtitle={
        manifest.final_video_path
          ? `manifest.final_video_path → ${manifest.final_video_path}`
          : "No final video yet — assemble or build first."
      }
    >
      {manifest.final_video_path ? (
        <video
          key={`${manifest.final_video_path}-${outputs.length}`}
          src={fileUrl(ctx.projectId, manifest.final_video_path)}
          controls
          preload="metadata"
          className="mx-auto max-h-[70vh] w-auto rounded border border-studio-border"
        />
      ) : outputs.length > 0 ? (
        <div className="space-y-2">
          <p className="text-xs text-studio-muted">
            Files in 05_output/ (not registered as final yet):
          </p>
          <div className="flex flex-wrap gap-1.5">
            {outputs.map((name) => (
              <a
                key={name}
                href={fileUrl(ctx.projectId, `05_output/${name}`)}
                target="_blank"
                rel="noreferrer"
                className="rounded border border-studio-border bg-studio-raised px-2 py-1 font-mono text-[10px] text-cyan-300 hover:border-cyan-500/40"
              >
                {name}
              </a>
            ))}
          </div>
        </div>
      ) : (
        <Empty>05_output/ is empty.</Empty>
      )}
    </Card>
  );
}

function MetadataCard({ ctx }: { ctx: ProjectContextValue }) {
  const { detail, patchProject } = ctx;
  const manifest = detail.manifest;

  const [caption, setCaption] = useState(manifest.caption);
  const [hashtags, setHashtags] = useState(manifest.hashtags.join(", "));
  const [cta, setCta] = useState(manifest.cta_comment_question);
  const [hook, setHook] = useState(manifest.hook_text_overlay);
  const [saving, setSaving] = useState(false);
  const [savedNote, setSavedNote] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    setCaption(manifest.caption);
    setHashtags(manifest.hashtags.join(", "));
    setCta(manifest.cta_comment_question);
    setHook(manifest.hook_text_overlay);
  }, [manifest.caption, manifest.hashtags, manifest.cta_comment_question, manifest.hook_text_overlay]);

  const save = async () => {
    setSaving(true);
    setError(null);
    setSavedNote(null);
    try {
      const updates: Record<string, unknown> = {};
      if (caption !== manifest.caption) updates.caption = caption;
      if (hook !== manifest.hook_text_overlay) updates.hook_text_overlay = hook;
      if (cta !== manifest.cta_comment_question) updates.cta_comment_question = cta;
      const nextTags = hashtags
        .split(",")
        .map((tag) => tag.trim())
        .filter(Boolean)
        .map((tag) => (tag.startsWith("#") ? tag : `#${tag}`));
      if (JSON.stringify(nextTags) !== JSON.stringify(manifest.hashtags)) {
        updates.hashtags = nextTags;
      }
      if (Object.keys(updates).length === 0) {
        setSavedNote("Nothing changed.");
      } else {
        const response = await patchProject(updates);
        setSavedNote(response ? `Saved: ${response.updated.join(", ")}` : null);
      }
    } catch (err) {
      setError(msg(err));
    } finally {
      setSaving(false);
    }
  };

  const copyCaption = async () => {
    try {
      await navigator.clipboard.writeText(
        `${caption}\n\n${manifest.hashtags.join(" ")}`,
      );
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1500);
    } catch {
      /* clipboard unavailable: ignore */
    }
  };

  return (
    <Card
      title="Publishing metadata"
      subtitle="Caption, hashtags, CTA and hook — audience-facing copy for the upload."
      actions={
        <Btn onClick={copyCaption} variant="ghost" title="Copy caption + hashtags">
          <ClipboardCopy className="h-3.5 w-3.5" />
          {copied ? "Copied!" : "Copy"}
        </Btn>
      }
    >
      <div className="grid gap-3 lg:grid-cols-2">
        <Field label="Caption" hint="Paste-ready description for the upload.">
          <TextArea value={caption} onChange={setCaption} rows={3} />
        </Field>
        <div className="space-y-3">
          <Field label="Hashtags" hint="Comma separated (3-6); '#' added automatically.">
            <TextInput
              value={hashtags}
              onChange={setHashtags}
              className="font-mono"
              placeholder="#anime, #aita, #darkfantasy"
            />
          </Field>
          <Field label="CTA comment question" hint="Pinned question to farm comments.">
            <TextInput value={cta} onChange={setCta} />
          </Field>
          <Field label="Hook overlay text" hint="Also editable in Music & Look.">
            <TextInput value={hook} onChange={setHook} />
          </Field>
        </div>
      </div>
      <div className="mt-3 flex items-center gap-2">
        <Btn onClick={save} busy={saving}>
          Save metadata
        </Btn>
        {savedNote && (
          <span className="text-[11px] text-emerald-300">{savedNote}</span>
        )}
      </div>
      {error && <ErrorNote message={error} />}
    </Card>
  );
}

// ---------------------------------------------------------------------------
// Uploads
// ---------------------------------------------------------------------------

function UploadCard({ ctx }: { ctx: ProjectContextValue }) {
  const { detail } = ctx;
  const manifest = detail.manifest;
  const { trackJob } = useJobs();

  const outputs = detail.inventory["05_output"];
  const defaultVideo =
    manifest.final_video_path && outputs.some((name) =>
      manifest.final_video_path?.endsWith(name),
    )
      ? outputs.find((name) => manifest.final_video_path?.endsWith(name)) ?? null
      : outputs[0] ?? null;

  const [tiktokVideo, setTiktokVideo] = useState<string>(defaultVideo ?? "");
  const [ytVideo, setYtVideo] = useState<string>(defaultVideo ?? "");
  const [privacy, setPrivacy] = useState("private");
  const [categoryId, setCategoryId] = useState("");
  const [publishAt, setPublishAt] = useState("");
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const videoOptions = outputs.length
    ? outputs.map((name) => ({ value: name, label: name }))
    : [{ value: "", label: "no files in 05_output/" }];

  const run = async (
    label: string,
    action: () => Promise<JobRecord>,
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

  return (
    <Card
      title="Upload drafts"
      subtitle="Official APIs only — the reel lands as a DRAFT; publishing is always a manual decision in the app."
    >
      {outputs.length === 0 ? (
        <Empty>Assemble or build the reel first — uploads need a file in 05_output/.</Empty>
      ) : (
        <div className="grid gap-4 lg:grid-cols-2">
          {/* TikTok */}
          <div className="space-y-2 rounded border border-studio-border bg-studio-raised/50 p-3">
            <p className="flex items-center gap-1.5 text-xs font-semibold text-studio-bright">
              <Upload className="h-3.5 w-3.5 text-cyan-400" />
              TikTok — Content Posting API v2
            </p>
            <Field label="Video">
              <Select value={tiktokVideo} onChange={setTiktokVideo} options={videoOptions} />
            </Field>
            <p className="text-[11px] text-studio-muted">
              Needs <span className="font-mono">studio auth-tiktok</span> done in a
              terminal first (tokens in <span className="font-mono">.tiktok_token.json</span>).
              The AIGC label stays <span className="font-mono">true</span>.
            </p>
            <Btn
              onClick={() =>
                run("tiktok", () =>
                  jobUploadTikTok(ctx.projectId, {
                    video: tiktokVideo || null,
                  }),
                )
              }
              disabled={!tiktokVideo}
              busy={busy === "tiktok"}
              variant="accent"
            >
              Upload TikTok draft
            </Btn>
          </div>

          {/* YouTube */}
          <div className="space-y-2 rounded border border-studio-border bg-studio-raised/50 p-3">
            <p className="flex items-center gap-1.5 text-xs font-semibold text-studio-bright">
              <Upload className="h-3.5 w-3.5 text-rose-400" />
              YouTube — Data API v3
            </p>
            <Field label="Video">
              <Select value={ytVideo} onChange={setYtVideo} options={videoOptions} />
            </Field>
            <div className="grid grid-cols-2 gap-2">
              <Field label="Privacy">
                <Select
                  value={privacy}
                  onChange={setPrivacy}
                  options={[
                    { value: "private", label: "private" },
                    { value: "unlisted", label: "unlisted" },
                    { value: "public", label: "public" },
                  ]}
                />
              </Field>
              <Field label="Category id" hint="Optional (24 = Entertainment).">
                <TextInput
                  value={categoryId}
                  onChange={setCategoryId}
                  placeholder="24"
                  className="font-mono"
                />
              </Field>
            </div>
            <Field
              label="Publish at (ISO 8601)"
              hint={
                privacy === "private"
                  ? "Only honored with privacy=private (scheduled premiere)."
                  : "Disabled: publishAt requires privacy=private."
              }
            >
              <TextInput
                value={publishAt}
                onChange={setPublishAt}
                placeholder="2026-12-31T20:00:00Z"
                className="font-mono"
                type="datetime-local"
              />
            </Field>
            <Btn
              onClick={() =>
                run("youtube", () =>
                  jobUploadYouTube(ctx.projectId, {
                    video: ytVideo || null,
                    privacy,
                    category_id: categoryId.trim() || undefined,
                    publish_at:
                      privacy === "private" && publishAt.trim()
                        ? new Date(publishAt).toISOString()
                        : null,
                  }),
                )
              }
              disabled={!ytVideo}
              busy={busy === "youtube"}
              variant="accent"
            >
              Upload YouTube
            </Btn>
          </div>
        </div>
      )}
      {error && <ErrorNote message={error} />}
      <div className="mt-3">
        <Note>
          is_aigc is <span className="font-mono">{String(manifest.is_aigc)}</span> —
          AI-generated content must stay labeled. No browser automation, no
          official copyrighted music.
        </Note>
      </div>
    </Card>
  );
}

// ---------------------------------------------------------------------------
// View
// ---------------------------------------------------------------------------

export default function OutputView() {
  const ctx = useOutletContext<ProjectContextValue>();
  return (
    <div className="space-y-4">
      <ValidateCard ctx={ctx} />
      <AssembleCard ctx={ctx} />
      <BuildCard ctx={ctx} />
      <ContinuumCard ctx={ctx} />
      <PrevisCard ctx={ctx} />
      <FinalReelCard ctx={ctx} />
      <MetadataCard ctx={ctx} />
      <UploadCard ctx={ctx} />
    </div>
  );
}