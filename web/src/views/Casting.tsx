/**
 * Casting & Scenarios: character profiles/states, reference uploads (base /
 * real / body / env), body-sheet copies, casting jobs and locations/phases.
 * Everything persists through the shared ``studio.edits`` contract.
 */

import { useState } from "react";
import { useOutletContext } from "react-router-dom";
import { Copy, Upload, UserRound, Wand2 } from "lucide-react";

import {
  copyBodySheet,
  fileUrl,
  jobCast,
  jobRefs,
  uploadRef,
  type RefKind,
} from "../api/client";
import {
  Badge,
  Btn,
  Card,
  Empty,
  ErrorNote,
  Field,
  Note,
  TextArea,
  TextInput,
  Toggle,
} from "../components/ui";
import { LabeledTip } from "../components/HelpTip";
import { useJobs } from "../context/JobsContext";
import { workflowInstalled } from "../lib/capabilities";
import { useCapabilities } from "../lib/useCapabilities";
import { msg, slugifyName } from "../lib/utils";
import type { ProjectContextValue } from "./ProjectShell";

// ---------------------------------------------------------------------------
// Reference uploads
// ---------------------------------------------------------------------------

const KIND_META: Record<RefKind, { title: string; naming: string; hint: string }> = {
  base: {
    title: "Base references",
    naming: "<slug>.<ext>",
    hint: "Settei sheets, multi-angle photos or plain portraits the casting step consumes.",
  },
  real: {
    title: "Live-action portraits",
    naming: "<slug>_real.<ext>",
    hint: "Pre-made photoreal portraits — casting skips them unless forced.",
  },
  body: {
    title: "Body sheets",
    naming: "<slug>_body.<ext>",
    hint: "Full-body turnaround sheets (also derivable by the cast with body_sheets).",
  },
  env: {
    title: "Environment plates",
    naming: "env_<slug>.<ext>",
    hint: "Location references consumed by keyframe generation.",
  },
};

function UploadGroup({
  ctx,
  kind,
}: {
  ctx: ProjectContextValue;
  kind: RefKind;
}) {
  const meta = KIND_META[kind];
  const [file, setFile] = useState<File | null>(null);
  const [slug, setSlug] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const upload = async () => {
    if (!file) return;
    setBusy(true);
    setError(null);
    try {
      await uploadRef(ctx.projectId, file, kind, slug.trim() || null);
      setFile(null);
      setSlug("");
      ctx.refresh();
    } catch (err) {
      setError(msg(err));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="rounded border border-studio-border bg-studio-raised/50 p-3">
      <p className="text-xs font-semibold text-studio-bright">{meta.title}</p>
      <p className="mt-0.5 text-[11px] text-studio-muted">{meta.hint}</p>
      <p className="mt-1 font-mono text-[10px] text-studio-muted">→ {meta.naming}</p>
      <div className="mt-2 flex flex-wrap items-center gap-2">
        <label className="cursor-pointer rounded border border-studio-border bg-studio-raised px-2.5 py-1.5 text-[11px] text-studio-text hover:border-studio-border-strong">
          <input
            type="file"
            accept=".png,.jpg,.jpeg,.webp"
            className="hidden"
            onChange={(event) => {
              const picked = event.target.files?.[0];
              if (picked) setFile(picked);
              event.target.value = "";
            }}
          />
          {file ? file.name : "Choose image…"}
        </label>
        <TextInput
          value={slug}
          onChange={setSlug}
          placeholder="slug (optional)"
          className="w-36 font-mono"
        />
        <Btn onClick={upload} disabled={!file} busy={busy} variant="ghost">
          <Upload className="h-3.5 w-3.5" />
          Upload
        </Btn>
      </div>
      {error && <ErrorNote message={error} />}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Character card
// ---------------------------------------------------------------------------

function CharacterCard({ ctx, name }: { ctx: ProjectContextValue; name: string }) {
  const { detail, patchProject } = ctx;
  const manifest = detail.manifest;
  const slug = slugifyName(name);

  const [profile, setProfile] = useState(
    manifest.character_profiles[slug] ?? "",
  );
  const [series, setSeries] = useState(manifest.character_series[slug] ?? "");
  const [stateBase, setStateBase] = useState(
    manifest.character_states[slug]?.base ?? "",
  );
  const [statePrompt, setStatePrompt] = useState(
    manifest.character_states[slug]?.prompt ?? "",
  );
  const [note, setNote] = useState("");
  const [bodySheets, setBodySheets] = useState(false);
  const [saving, setSaving] = useState(false);
  const [castBusy, setCastBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const { trackJob } = useJobs();
  const refs = detail.inventory["00_refs"];
  const baseRefs = refs.base.filter((f) => f.startsWith(slug));
  const realRefs = refs.real.filter((f) => f.includes(`${slug}_real.`));
  const bodyRefs = refs.body.filter((f) => f.includes(`${slug}_body.`));

  const save = async () => {
    setSaving(true);
    setError(null);
    try {
      const updates: Record<string, unknown> = {
        character_profiles: { ...manifest.character_profiles, [slug]: profile },
        character_series: { ...manifest.character_series, [slug]: series },
      };
      if (stateBase.trim() || statePrompt.trim()) {
        updates.character_states = {
          ...manifest.character_states,
          [slug]: { base: stateBase, prompt: statePrompt },
        };
      }
      const response = await patchProject(updates);
      if (response && response.updated.length === 0) {
        setError("Nothing changed.");
      }
    } catch (err) {
      setError(msg(err));
    } finally {
      setSaving(false);
    }
  };

  const cast = async () => {
    setCastBusy(true);
    setError(null);
    try {
      const record = await jobCast(ctx.projectId, {
        character: name,
        note: note.trim() || null,
        body_sheets: bodySheets,
        force: false,
      });
      trackJob(record);
    } catch (err) {
      setError(msg(err));
    } finally {
      setCastBusy(false);
    }
  };

  return (
    <div className="flex flex-col gap-3 rounded-lg border border-studio-border bg-studio-surface p-3">
      <div className="flex items-start justify-between gap-2">
        <div className="min-w-0">
          <p className="flex items-center gap-1.5 truncate text-sm font-semibold text-studio-bright">
            <UserRound className="h-4 w-4 shrink-0 text-indigo-400" />
            {name}
          </p>
          <p className="truncate font-mono text-[10px] text-studio-muted">{slug}</p>
        </div>
        <div className="flex shrink-0 flex-wrap justify-end gap-1">
          {realRefs.length > 0 && <Badge tone="good">portrait ✓</Badge>}
          {bodyRefs.length > 0 && <Badge tone="accent">body ✓</Badge>}
          {baseRefs.length === 0 && realRefs.length === 0 && (
            <Badge tone="warn">no refs</Badge>
          )}
        </div>
      </div>

      {(realRefs.length > 0 || baseRefs.length > 0) && (
        <div className="flex gap-2 overflow-x-auto">
          {[...realRefs, ...baseRefs].slice(0, 4).map((ref) => (
            <img
              key={ref}
              src={fileUrl(ctx.projectId, `00_refs/${ref}`)}
              alt={ref}
              title={ref}
              className="h-20 w-16 shrink-0 rounded border border-studio-border object-cover object-top"
              loading="lazy"
            />
          ))}
        </div>
      )}

      <Field label="Casting profile" hint="Physical description stamped into keyframe prompts.">
        <TextArea value={profile} onChange={setProfile} rows={3} />
      </Field>
      <div className="grid grid-cols-2 gap-2">
        <Field label="Series">
          <TextInput value={series} onChange={setSeries} placeholder="anime source" />
        </Field>
        <Field label="State base" hint="Continuity state key (e.g. 'wounded').">
          <TextInput value={stateBase} onChange={setStateBase} />
        </Field>
      </div>
      <Field label="State prompt" hint="How the state reads on camera.">
        <TextInput value={statePrompt} onChange={setStatePrompt} />
      </Field>

      <div className="flex flex-wrap items-center gap-2 border-t border-studio-border pt-2">
        <TextInput
          value={note}
          onChange={setNote}
          placeholder='casting note (e.g. "youthful 19yo face")'
          className="min-w-40 flex-1"
        />
        <Toggle
          checked={bodySheets}
          onChange={setBodySheets}
          label={<LabeledTip optionKey="body_sheets">Body sheets</LabeledTip>}
        />
        <Btn onClick={cast} busy={castBusy} variant="accent" title="Cast this character via Qwen Edit">
          <Wand2 className="h-3.5 w-3.5" />
          Cast
        </Btn>
        <Btn onClick={save} busy={saving} variant="ghost">
          Save
        </Btn>
      </div>
      {error && <ErrorNote message={error} />}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Locations & phases
// ---------------------------------------------------------------------------

function LocationsCard({ ctx }: { ctx: ProjectContextValue }) {
  const { detail, patchProject } = ctx;
  const manifest = detail.manifest;
  const [descriptions, setDescriptions] = useState<Record<string, string>>({});
  const [phases, setPhases] = useState<Record<string, { base: string; prompt: string }>>({});
  const [saving, setSaving] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const locationIds = Object.keys(manifest.locations);
  const phaseIds = Object.keys(manifest.location_phases);

  const saveLocation = async (id: string) => {
    setSaving(id);
    setError(null);
    try {
      await patchProject({
        locations: {
          ...manifest.locations,
          [id]: descriptions[id] ?? manifest.locations[id],
        },
      });
    } catch (err) {
      setError(msg(err));
    } finally {
      setSaving(null);
    }
  };

  const savePhase = async (id: string) => {
    setSaving(id);
    setError(null);
    try {
      const current = manifest.location_phases[id] ?? { base: "", prompt: "" };
      const next = phases[id] ?? current;
      await patchProject({
        location_phases: { ...manifest.location_phases, [id]: next },
      });
    } catch (err) {
      setError(msg(err));
    } finally {
      setSaving(null);
    }
  };

  if (locationIds.length === 0 && phaseIds.length === 0) {
    return (
      <Card title="Locations & phases">
        <Empty>
          No locations declared yet — the Director defines them when scaffolding a
          multi-location episode.
        </Empty>
      </Card>
    );
  }

  return (
    <Card
      title="Locations & phases"
      subtitle="Scenes reference locations by id; phases evolve a location across the reel."
    >
      <div className="space-y-3">
        {locationIds.map((id) => (
          <div key={id} className="rounded border border-studio-border bg-studio-raised/50 p-3">
            <p className="font-mono text-xs text-cyan-300">{id}</p>
            <div className="mt-2 flex items-end gap-2">
              <Field label="Description" className="flex-1">
                <TextArea
                  value={descriptions[id] ?? manifest.locations[id]}
                  onChange={(value) =>
                    setDescriptions((prev) => ({ ...prev, [id]: value }))
                  }
                  rows={2}
                />
              </Field>
              <Btn onClick={() => saveLocation(id)} busy={saving === id} variant="ghost">
                Save
              </Btn>
            </div>
          </div>
        ))}
        {phaseIds.map((id) => {
          const current = manifest.location_phases[id];
          const values = phases[id] ?? {
            base: current?.base ?? "",
            prompt: current?.prompt ?? "",
          };
          return (
            <div key={id} className="rounded border border-studio-border bg-studio-raised/50 p-3">
              <p className="font-mono text-xs text-amber-300">
                {id} <span className="text-studio-muted">(phase)</span>
              </p>
              <div className="mt-2 grid gap-2 md:grid-cols-2">
                <Field label="Base">
                  <TextInput
                    value={values.base}
                    onChange={(value) =>
                      setPhases((prev) => ({ ...prev, [id]: { ...values, base: value } }))
                    }
                  />
                </Field>
                <Field label="Prompt">
                  <TextInput
                    value={values.prompt}
                    onChange={(value) =>
                      setPhases((prev) => ({ ...prev, [id]: { ...values, prompt: value } }))
                    }
                  />
                </Field>
              </div>
              <div className="mt-2 flex justify-end">
                <Btn onClick={() => savePhase(id)} busy={saving === id} variant="ghost">
                  Save
                </Btn>
              </div>
            </div>
          );
        })}
      </div>
      {error && <ErrorNote message={error} />}
    </Card>
  );
}

// ---------------------------------------------------------------------------
// Body-sheet copy
// ---------------------------------------------------------------------------

function BodySheetCopy({ ctx }: { ctx: ProjectContextValue }) {
  const bodyRefs = ctx.detail.inventory["00_refs"].body;
  const sources = bodyRefs.map((f) => f.replace(/_body\.[^.]+$/, ""));
  const [source, setSource] = useState(sources[0] ?? "");
  const [target, setTarget] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  if (sources.length === 0) return null;

  const copy = async () => {
    if (!source || !target.trim()) return;
    setBusy(true);
    setError(null);
    try {
      await copyBodySheet(ctx.projectId, source, slugifyName(target));
      setTarget("");
      ctx.refresh();
    } catch (err) {
      setError(msg(err));
    } finally {
      setBusy(false);
    }
  };

  return (
    <Card
      title="Copy body sheet"
      subtitle="One-click clone of an existing <slug>_body sheet to another character (no GPU)."
    >
      <div className="flex flex-wrap items-end gap-2">
        <Field label="Source" className="w-44">
          <TextInput value={source} onChange={setSource} className="font-mono" />
        </Field>
        <Field label="Target character" className="w-44">
          <TextInput
            value={target}
            onChange={setTarget}
            placeholder="name or slug"
            className="font-mono"
          />
        </Field>
        <Btn onClick={copy} disabled={!target.trim()} busy={busy} variant="ghost">
          <Copy className="h-3.5 w-3.5" />
          Copy
        </Btn>
      </div>
      {error && <ErrorNote message={error} />}
    </Card>
  );
}

// ---------------------------------------------------------------------------
// View
// ---------------------------------------------------------------------------

export default function CastingView() {
  const ctx = useOutletContext<ProjectContextValue>();
  const caps = useCapabilities();
  const { trackJob } = useJobs();
  const manifest = ctx.detail.manifest;

  const [bodySheets, setBodySheets] = useState(false);
  const [force, setForce] = useState(false);
  const [singleCharacter, setSingleCharacter] = useState("");
  const [singleNote, setSingleNote] = useState("");
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const qwenInstalled = workflowInstalled(caps, "qwen_edit");

  const run = async (label: string, action: () => Promise<import("../types/studio").JobRecord>) => {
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
    <div className="space-y-4">
      <Card
        title="Casting"
        subtitle="References in 00_refs/ become ultra-photorealistic live-action portraits via Qwen Edit."
        actions={
          <div className="flex flex-wrap items-center gap-2">
            {qwenInstalled === false && (
              <Badge tone="bad">qwen_edit workflow missing</Badge>
            )}
            <Btn
              onClick={() => run("refs", () => jobRefs(ctx.projectId))}
              busy={busy === "refs"}
              variant="ghost"
            >
              Fetch refs
            </Btn>
            <Toggle
          checked={bodySheets}
          onChange={setBodySheets}
          label={<LabeledTip optionKey="body_sheets">Body sheets</LabeledTip>}
        />
            <Toggle checked={force} onChange={setForce} label="Force" />
            <Btn
              onClick={() =>
                run("cast", () =>
                  jobCast(ctx.projectId, { body_sheets: bodySheets, force }),
                )
              }
              busy={busy === "cast"}
              variant="accent"
            >
              <Wand2 className="h-3.5 w-3.5" />
              Cast all
            </Btn>
          </div>
        }
      >
        {manifest.characters.length === 0 ? (
          <Empty>No characters in the manifest yet.</Empty>
        ) : (
          <div className="flex flex-wrap items-end gap-2">
            <Field label="Cast one character" className="w-52">
              <TextInput
                value={singleCharacter}
                onChange={setSingleCharacter}
                placeholder="name or slug"
                className="font-mono"
              />
            </Field>
            <Field label="Puntual note (appended last)" className="min-w-56 flex-1">
              <TextInput
                value={singleNote}
                onChange={setSingleNote}
                placeholder='e.g. "youthful 19yo face, zero wrinkles"'
              />
            </Field>
            <Btn
              onClick={() =>
                run("cast-one", () =>
                  jobCast(ctx.projectId, {
                    character: singleCharacter,
                    note: singleNote.trim() || null,
                  }),
                )
              }
              disabled={!singleCharacter.trim()}
              busy={busy === "cast-one"}
            >
              Cast
            </Btn>
          </div>
        )}
        <div className="mt-3">
          <Note>
            GPU rule: casting unloads Strata from VRAM first and frees ComfyUI
            afterwards — run one job at a time (the queue enforces it).
          </Note>
        </div>
      </Card>

      {manifest.characters.length > 0 && (
        <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-3">
          {manifest.characters.map((name) => (
            <CharacterCard key={name} ctx={ctx} name={name} />
          ))}
        </div>
      )}

      <Card
        title="Reference uploads"
        subtitle="Pillow-verified images; manual files are always kept (never overwritten)."
      >
        <div className="grid gap-3 md:grid-cols-2">
          {(Object.keys(KIND_META) as RefKind[]).map((kind) => (
            <UploadGroup key={kind} ctx={ctx} kind={kind} />
          ))}
        </div>
      </Card>

      <BodySheetCopy ctx={ctx} />
      <LocationsCard ctx={ctx} />

      {error && <ErrorNote message={error} />}
    </div>
  );
}
