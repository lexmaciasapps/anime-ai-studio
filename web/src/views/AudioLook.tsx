/**
 * Music & Look: dialogue engine / format, ACE-Step soundtrack + uploads,
 * narration voice design, subtitles and the cinematic look (grade,
 * atmosphere, framing flags, style bible).
 */

import { useEffect, useState } from "react";
import { useOutletContext } from "react-router-dom";
import {
  Captions,
  Music4,
  Mic,
  Palette,
  Upload,
  Wand2,
} from "lucide-react";

import {
  jobMusic,
  jobSubtitles,
  jobTts,
  uploadMusic,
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
  OptionHelp,
  Select,
  TextArea,
  TextInput,
  Toggle,
} from "../components/ui";
import { LabeledTip } from "../components/HelpTip";
import { useJobs } from "../context/JobsContext";
import { findOption, workflowInstalled } from "../lib/capabilities";
import { useCapabilities } from "../lib/useCapabilities";
import { msg } from "../lib/utils";
import type { ProjectContextValue } from "./ProjectShell";

// ---------------------------------------------------------------------------
// Dialogue engine + format
// ---------------------------------------------------------------------------

function EngineCard({ ctx }: { ctx: ProjectContextValue }) {
  const { detail, patchProject } = ctx;
  const manifest = detail.manifest;
  const caps = useCapabilities();

  const [engine, setEngine] = useState(manifest.dialogue_engine);
  const [fps, setFps] = useState<number | null>(manifest.fps);
  const [duration, setDuration] = useState<number | null>(
    manifest.target_duration_sec,
  );
  const [styleMode, setStyleMode] = useState(manifest.style_mode);
  const [saving, setSaving] = useState(false);
  const [savedNote, setSavedNote] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  // Keep the form honest when the manifest changes underneath (jobs/edits).
  useEffect(() => {
    setEngine(manifest.dialogue_engine);
    setFps(manifest.fps);
    setDuration(manifest.target_duration_sec);
    setStyleMode(manifest.style_mode);
  }, [manifest.dialogue_engine, manifest.fps, manifest.target_duration_sec, manifest.style_mode]);

  const save = async () => {
    setSaving(true);
    setError(null);
    setSavedNote(null);
    try {
      const updates: Record<string, unknown> = {};
      if (engine !== manifest.dialogue_engine) updates.dialogue_engine = engine;
      if (fps !== manifest.fps && fps !== null) updates.fps = fps;
      if (duration !== manifest.target_duration_sec && duration !== null) {
        updates.target_duration_sec = duration;
      }
      if (styleMode !== manifest.style_mode) updates.style_mode = styleMode;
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

  const engineHelp = caps ? findOption(caps, "dialogue_engine") : undefined;

  return (
    <Card
      title="Engine & format"
      subtitle="How dialogue reaches the reel and the master format."
      actions={
        <Badge tone={manifest.v2v_mode ? "accent" : "neutral"}>
          {manifest.aspect_ratio} · {manifest.fps} fps
        </Badge>
      }
    >
      <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-4">
        <Field
          label={
            <LabeledTip optionKey="dialogue_engine" value={engine}>
              Dialogue engine
            </LabeledTip>
          }
          hint="tts = Qwen3-TTS narration over clips; h3_native = MiniMax H3 synthesizes dialogue + SFX + ambience inside the video."
        >
          <Select
            value={engine}
            onChange={(value) => setEngine(value as typeof engine)}
            options={[
              { value: "tts", label: "tts — narration over clips" },
              { value: "h3_native", label: "h3_native — native H3 mix" },
            ]}
          />
        </Field>
        <Field label={<LabeledTip optionKey="fps">FPS</LabeledTip>}>
          <Select
            value={String(fps ?? 24)}
            onChange={(value) => setFps(Number(value))}
            options={[
              { value: "24", label: "24" },
              { value: "30", label: "30" },
            ]}
          />
        </Field>
        <Field label="Target duration (s)">
          <NumberInput
            value={duration}
            onChange={setDuration}
            min={10}
            max={120}
            step={5}
          />
        </Field>
        <Field
          label={
            <LabeledTip optionKey="style_mode" value={styleMode}>
              Style mode
            </LabeledTip>
          }
          hint="story = narrative arc; trailer = 50-70% pure action."
        >
          <Select
            value={styleMode}
            onChange={(value) => setStyleMode(value as typeof styleMode)}
            options={[
              { value: "story", label: "story" },
              { value: "trailer", label: "trailer" },
            ]}
          />
        </Field>
      </div>
      <OptionHelp option={engineHelp} />
      <div className="mt-3 flex items-center gap-2">
        <Btn onClick={save} busy={saving}>
          Save format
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
// Music
// ---------------------------------------------------------------------------

function MusicCard({ ctx }: { ctx: ProjectContextValue }) {
  const { detail, patchProject, refresh } = ctx;
  const manifest = detail.manifest;
  const caps = useCapabilities();
  const { trackJob } = useJobs();

  const [mood, setMood] = useState(manifest.music_mood);
  const [lyrics, setLyrics] = useState(manifest.music_lyrics);
  const [startSec, setStartSec] = useState<number | null>(
    manifest.music_start_sec,
  );
  const [tags, setTags] = useState("");
  const [lyricsOverride, setLyricsOverride] = useState("");
  const [force, setForce] = useState(false);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const aceInstalled = workflowInstalled(caps, "ace_step_music");
  const beds = detail.inventory["00_music"];
  const currentBed = manifest.music_path;

  const saveMeta = async () => {
    setBusy("meta");
    setError(null);
    try {
      const updates: Record<string, unknown> = {};
      if (mood !== manifest.music_mood) updates.music_mood = mood;
      if (lyrics !== manifest.music_lyrics) updates.music_lyrics = lyrics;
      if (startSec !== manifest.music_start_sec && startSec !== null) {
        updates.music_start_sec = startSec;
      }
      if (Object.keys(updates).length > 0) await patchProject(updates);
    } catch (err) {
      setError(msg(err));
    } finally {
      setBusy(null);
    }
  };

  const generate = async () => {
    setBusy("gen");
    setError(null);
    try {
      trackJob(
        await jobMusic(ctx.projectId, {
          tags: tags.trim() || null,
          lyrics: lyricsOverride.trim() || null,
          force,
        }),
      );
    } catch (err) {
      setError(msg(err));
    } finally {
      setBusy(null);
    }
  };

  const upload = async (file: File | null) => {
    if (!file) return;
    setBusy("upload");
    setError(null);
    try {
      await uploadMusic(ctx.projectId, file);
      refresh();
    } catch (err) {
      setError(msg(err));
    } finally {
      setBusy(null);
    }
  };

  return (
    <Card
      title="Soundtrack"
      subtitle="ACE-Step 1.5 renders an episode-original bed from music_mood + music_lyrics. Assembly prefers it over assets/music/."
      actions={
        aceInstalled === false ? (
          <Badge tone="bad">ace_step_music workflow missing</Badge>
        ) : (
          <Badge tone="neutral">ACE-Step ready</Badge>
        )
      }
    >
      <div className="grid gap-3 lg:grid-cols-2">
        <div className="space-y-3">
          <Field
            label="Music mood"
            hint="Royalty-free description only: instruments, tempo, mood — never real songs or artists."
          >
            <TextArea value={mood} onChange={setMood} rows={2} />
          </Field>
          <Field
            label="Music lyrics / structure"
            hint='Defaults to "[Instrumental]". Structured sections like "[Choir - Haunting Dark Chants]" add a vocal layer.'
          >
            <TextArea
              value={lyrics}
              onChange={setLyrics}
              rows={3}
              placeholder="[Instrumental]"
            />
          </Field>
          <div className="flex items-end gap-2">
            <Field
              label={<LabeledTip optionKey="music_start_sec">Bed start (s)</LabeledTip>}
              hint="Skip the bed intro."
              className="w-32"
            >
              <NumberInput value={startSec} onChange={setStartSec} step={1} min={0} />
            </Field>
            <Btn onClick={saveMeta} busy={busy === "meta"} variant="ghost">
              Save bed meta
            </Btn>
          </div>
        </div>

        <div className="space-y-3">
          <div className="rounded border border-studio-border bg-studio-raised/50 p-3">
            <p className="text-[11px] font-medium uppercase tracking-wider text-studio-muted">
              Generate (ACE-Step 1.5 · GPU)
            </p>
            <div className="mt-2 space-y-2">
              <TextInput
                value={tags}
                onChange={setTags}
                placeholder="style tags override (optional, e.g. 'dark orchestral, 90 bpm')"
              />
              <TextInput
                value={lyricsOverride}
                onChange={setLyricsOverride}
                placeholder='lyrics override (optional, default "[Instrumental]")'
              />
              <div className="flex items-center gap-3">
                <Toggle checked={force} onChange={setForce} label="Force re-render" />
                <Btn
                  onClick={generate}
                  busy={busy === "gen"}
                  disabled={aceInstalled === false}
                  variant="accent"
                >
                  <Music4 className="h-3.5 w-3.5" />
                  Generate bed
                </Btn>
              </div>
            </div>
          </div>

          <div className="rounded border border-studio-border bg-studio-raised/50 p-3">
            <p className="text-[11px] font-medium uppercase tracking-wider text-studio-muted">
              Upload bed (no GPU)
            </p>
            <label className="mt-2 inline-flex cursor-pointer items-center gap-1.5 rounded border border-studio-border bg-studio-raised px-2.5 py-1.5 text-[11px] text-studio-text hover:border-studio-border-strong">
              <input
                type="file"
                accept=".mp3,.wav,.m4a,.aac,.ogg,.flac"
                className="hidden"
                onChange={(event) => {
                  const picked = event.target.files?.[0];
                  if (picked) upload(picked);
                  event.target.value = "";
                }}
              />
              <Upload className="h-3.5 w-3.5" />
              {busy === "upload" ? "Uploading…" : "Choose audio file…"}
            </label>
            <p className="mt-1.5 text-[11px] text-studio-muted">
              Lands in <span className="font-mono">00_music/</span>; pick it at
              assemble time (Output tab).
            </p>
          </div>

          <div className="space-y-1.5">
            <p className="text-[11px] font-medium uppercase tracking-wider text-studio-muted">
              Beds on disk ({beds.length})
            </p>
            {beds.length === 0 ? (
              <Empty>No beds in 00_music/ yet.</Empty>
            ) : (
              <div className="flex flex-wrap gap-1.5">
                {beds.map((bed) => (
                  <span
                    key={bed}
                    className={
                      currentBed && bed === currentBed
                        ? "rounded border border-emerald-500/40 bg-emerald-500/10 px-2 py-1 font-mono text-[10px] text-emerald-300"
                        : "rounded border border-studio-border bg-studio-raised px-2 py-1 font-mono text-[10px] text-studio-muted"
                    }
                    title={
                      currentBed && bed === currentBed
                        ? "Current manifest.music_path"
                        : undefined
                    }
                  >
                    {bed}
                    {currentBed && bed === currentBed ? " ✓" : ""}
                  </span>
                ))}
              </div>
            )}
          </div>
        </div>
      </div>
      <div className="mt-3">
        <Note>
          Bed length is <span className="font-mono">max(45 s, reel + 10 s)</span>;
          assembly loops/trims it. Music never uses copyrighted tracks — the mood
          describes royalty-free instrumentation.
        </Note>
      </div>
      {error && <ErrorNote message={error} />}
    </Card>
  );
}

// ---------------------------------------------------------------------------
// Narration & voice
// ---------------------------------------------------------------------------

function VoiceCard({ ctx }: { ctx: ProjectContextValue }) {
  const { detail, patchProject } = ctx;
  const manifest = detail.manifest;
  const caps = useCapabilities();
  const { trackJob } = useJobs();

  const [voice, setVoice] = useState(manifest.voice_instruct);
  const [sceneId, setSceneId] = useState("");
  const [force, setForce] = useState(false);
  const [saving, setSaving] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    setVoice(manifest.voice_instruct);
  }, [manifest.voice_instruct]);

  const voicedScenes = manifest.scenes.filter(
    (scene) => scene.narration_text.trim().length > 0,
  ).length;

  const save = async () => {
    setSaving(true);
    setError(null);
    try {
      if (voice !== manifest.voice_instruct) {
        await patchProject({ voice_instruct: voice });
      }
    } catch (err) {
      setError(msg(err));
    } finally {
      setSaving(false);
    }
  };

  const runTts = async () => {
    setBusy(true);
    setError(null);
    try {
      trackJob(
        await jobTts(ctx.projectId, {
          scene: sceneId === "" ? null : Number(sceneId),
          force,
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
      title="Narration & voice"
      subtitle="Qwen3-TTS voice design renders 03_audio/scene_XX.wav per narrated scene."
      actions={
        <Badge tone="neutral">
          {voicedScenes}/{manifest.scenes.length} narrated
        </Badge>
      }
    >
      <div className="grid gap-3 lg:grid-cols-2">
        <Field
          label={<LabeledTip optionKey="voice_instruct">Global voice instruct</LabeledTip>}
          hint="Timbre / pitch / cadence prompt for every scene without its own voice_instruct."
        >
          <TextArea value={voice} onChange={setVoice} rows={3} />
        </Field>
        <div className="space-y-3">
          <div className="grid grid-cols-2 gap-2">
            <Field label="Scene" hint="Empty = all narrated scenes.">
              <Select
                value={sceneId}
                onChange={setSceneId}
                options={[
                  { value: "", label: "all scenes" },
                  ...manifest.scenes.map((scene) => ({
                    value: String(scene.scene_id),
                    label: `scene ${String(scene.scene_id).padStart(2, "0")}`,
                  })),
                ]}
              />
            </Field>
            <div className="flex items-end pb-1.5">
              <Toggle checked={force} onChange={setForce} label="Force re-render" />
            </div>
          </div>
          <div className="flex gap-2">
            <Btn onClick={runTts} busy={busy} variant="accent">
              <Mic className="h-3.5 w-3.5" />
              Render TTS
            </Btn>
            <Btn onClick={save} busy={saving} variant="ghost">
              Save voice
            </Btn>
          </div>
          <p className="text-[11px] text-studio-muted">
            Per-scene voices: edit <span className="font-mono">voice_instruct</span>{" "}
            on the Scenes tab — the TTS job uses the scene voice when set.
          </p>
        </div>
      </div>
      <OptionHelp option={caps ? findOption(caps, "narration") : undefined} />
      {error && <ErrorNote message={error} />}
    </Card>
  );
}

// ---------------------------------------------------------------------------
// Subtitles
// ---------------------------------------------------------------------------

function SubtitlesCard({ ctx }: { ctx: ProjectContextValue }) {
  const { detail, patchProject } = ctx;
  const manifest = detail.manifest;
  const caps = useCapabilities();
  const { trackJob } = useJobs();

  const [style, setStyle] = useState(manifest.subtitle_style);
  const [saving, setSaving] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    setStyle(manifest.subtitle_style);
  }, [manifest.subtitle_style]);

  const save = async () => {
    setSaving(true);
    setError(null);
    try {
      if (style !== manifest.subtitle_style) {
        await patchProject({ subtitle_style: style });
      }
    } catch (err) {
      setError(msg(err));
    } finally {
      setSaving(false);
    }
  };

  const run = async () => {
    setBusy(true);
    setError(null);
    try {
      trackJob(await jobSubtitles(ctx.projectId, null));
    } catch (err) {
      setError(msg(err));
    } finally {
      setBusy(false);
    }
  };

  const captions = detail.inventory["04_subtitles"];
  const isJa = manifest.language === "ja";

  return (
    <Card
      title="Subtitles"
      subtitle="faster-whisper (CPU) aligns every narration word into a .ass karaoke track."
      actions={
        <Badge tone="neutral">
          subtitle_language: {manifest.subtitle_language ?? "—"}
        </Badge>
      }
    >
      <div className="grid gap-3 lg:grid-cols-2">
        <Field
          label={
            <LabeledTip optionKey="subtitle_style" value={style}>
              Subtitle style
            </LabeledTip>
          }
          hint={
            isJa
              ? "Ja reels: whisper detects the speech window and spreads subtitle_text inside it."
              : "Karaoke = word-level highlight; cinema = centered script style; none = no burn."
          }
        >
          <Select
            value={style}
            onChange={setStyle}
            options={[
              { value: "karaoke", label: "karaoke — word-level" },
              { value: "cinema", label: "cinema — centered" },
              { value: "none", label: "none" },
            ]}
          />
        </Field>
        <div className="flex items-end gap-2">
          <Btn onClick={save} busy={saving} variant="ghost">
            Save style
          </Btn>
          <Btn onClick={run} busy={busy} variant="accent">
            <Captions className="h-3.5 w-3.5" />
            Generate subtitles
          </Btn>
        </div>
      </div>
      {captions.length > 0 && (
        <p className="mt-2 font-mono text-[11px] text-studio-muted">
          on disk: {captions.join(", ")}
        </p>
      )}
      <OptionHelp option={caps ? findOption(caps, "subtitle_style") : undefined} />
      {error && <ErrorNote message={error} />}
    </Card>
  );
}

// ---------------------------------------------------------------------------
// Look
// ---------------------------------------------------------------------------

function LookCard({ ctx }: { ctx: ProjectContextValue }) {
  const { detail, patchProject } = ctx;
  const manifest = detail.manifest;
  const caps = useCapabilities();

  const [grade, setGrade] = useState(manifest.grade_preset);
  const [atmosphere, setAtmosphere] = useState(manifest.color_atmosphere);
  const [letterbox, setLetterbox] = useState(manifest.letterbox);
  const [tiktokFrame, setTiktokFrame] = useState(manifest.tiktok_frame);
  const [showHook, setShowHook] = useState(manifest.show_hook);
  const [hookText, setHookText] = useState(manifest.hook_text_overlay);
  const [styleBible, setStyleBible] = useState(manifest.style_bible ?? "");
  const [combatRules, setCombatRules] = useState(manifest.combat_rules);
  const [saving, setSaving] = useState(false);
  const [savedNote, setSavedNote] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const gradeLooks = caps?.grade_looks ?? {};
  const gradeOptions = ["none", ...Object.keys(gradeLooks)];

  const save = async () => {
    setSaving(true);
    setError(null);
    setSavedNote(null);
    try {
      const updates: Record<string, unknown> = {};
      if (grade !== manifest.grade_preset) updates.grade_preset = grade;
      if (atmosphere !== manifest.color_atmosphere) {
        updates.color_atmosphere = atmosphere;
      }
      if (letterbox !== manifest.letterbox) updates.letterbox = letterbox;
      if (tiktokFrame !== manifest.tiktok_frame) updates.tiktok_frame = tiktokFrame;
      if (showHook !== manifest.show_hook) updates.show_hook = showHook;
      if (hookText !== manifest.hook_text_overlay) {
        updates.hook_text_overlay = hookText;
      }
      if (styleBible !== (manifest.style_bible ?? "")) {
        updates.style_bible = styleBible || null;
      }
      if (combatRules !== manifest.combat_rules) updates.combat_rules = combatRules;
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

  return (
    <Card
      title="Cinema look"
      subtitle="Grade, atmosphere and framing flags stamped at assembly; prompts consume the style bible."
    >
      <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-4">
        <Field
          label={
            <LabeledTip optionKey="grade_preset" value={grade}>
              Grade preset
            </LabeledTip>
          }
          hint={gradeLooks[grade] ?? "35mm grade when 'none'."}
        >
          <Select value={grade} onChange={setGrade} options={gradeOptions} />
        </Field>
        <Field
          label={<LabeledTip optionKey="color_atmosphere">Color atmosphere</LabeledTip>}
          hint="Global light/color clause for every prompt."
          className="md:col-span-1"
        >
          <TextInput
            value={atmosphere}
            onChange={setAtmosphere}
            placeholder="warm amber sunset haze…"
          />
        </Field>
        <Field label={<LabeledTip optionKey="style_bible">Style bible</LabeledTip>} hint="Bundled name or .md path (optional).">
          <TextInput
            value={styleBible}
            onChange={setStyleBible}
            placeholder="assets/styles/…"
            className="font-mono"
          />
        </Field>
        <Field label="Hook overlay text" hint="First 2.8 s title card.">
          <TextInput value={hookText} onChange={setHookText} />
        </Field>
        <Field label="Combat rules" hint="Choreography constraints for action scenes." className="md:col-span-2">
          <TextArea value={combatRules} onChange={setCombatRules} rows={2} />
        </Field>
        <div className="flex flex-wrap items-center gap-4 md:col-span-2">
          <Toggle
            checked={letterbox}
            onChange={setLetterbox}
            label={<LabeledTip optionKey="letterbox">Letterbox</LabeledTip>}
            hint="Anamorphic bars."
          />
          <Toggle
            checked={tiktokFrame}
            onChange={setTiktokFrame}
            label={<LabeledTip optionKey="tiktok_frame">TikTok frame</LabeledTip>}
            hint="16:9 native render padded to 1080×1920, zero crop."
          />
          <Toggle
            checked={showHook}
            onChange={setShowHook}
            label={<LabeledTip optionKey="show_hook">Show hook</LabeledTip>}
            hint="Render the hook overlay."
          />
        </div>
      </div>
      <div className="mt-3">
        <OptionHelp
          option={caps ? findOption(caps, "grade_preset") : undefined}
        />
      </div>
      <div className="mt-3 flex items-center gap-2">
        <Btn onClick={save} busy={saving}>
          <Palette className="h-3.5 w-3.5" />
          Save look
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
// View
// ---------------------------------------------------------------------------

export default function AudioLookView() {
  const ctx = useOutletContext<ProjectContextValue>();
  void ctx;
  return (
    <div className="space-y-4">
      <EngineCard ctx={ctx} />
      <MusicCard ctx={ctx} />
      <VoiceCard ctx={ctx} />
      <SubtitlesCard ctx={ctx} />
      <LookCard ctx={ctx} />
      <Note>
        <span className="inline-flex items-center gap-1">
          <Wand2 className="h-3 w-3" /> Every GPU job here queues behind the
          shared RTX 5090 — the queue enforces one at a time.
        </span>
      </Note>
    </div>
  );
}