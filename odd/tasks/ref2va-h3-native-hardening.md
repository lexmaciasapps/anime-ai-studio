# Ref2VA / h3_native production hardening (RTX 5090, Black Clover `asta_yuno_vs_licht_canon`)

Apply 5 root-cause fixes from real production findings; keep `uv run pytest` green and
`uv run ruff check src tests` clean, with unit tests per change. Branch: main. Delivery:
verify + report per user request (no commit requested this turn; commits pending user decision).
Test runner: `uv run pytest`.

## Specs

- **S1 — `--dialogue-engine h3_native` native in `from-video`** (CLI + MCP + API + `v2v.py` + `gemini_director.py`):
  - Add `dialogue_engine: Literal["tts", "h3_native"] = "tts"` to `cli.from_video` (`--dialogue-engine`),
    `mcp_server.create_from_video`, `api.FromVideoBody` and `gemini_director.plan_to_manifest`.
  - Add optional field `h3_script: str = ""` to `GeminiPlannedScene` and propagate it in `plan_to_manifest`.
  - `v2v.extract_planned_segments`: accept `max_seg_sec: float = _PLANNED_MAX_SEG_SEC`; when
    `dialogue_engine == "h3_native"` allow up to `H3_MAX_CLIP_SEC` (15.0 s) instead of trimming to
    `_PLANNED_MAX_SEG_SEC` (5.0, the Wan VACE limit).
  - `plan_to_manifest`: when `dialogue_engine == "h3_native"` and `v2v_mode=False`: stamp
    `dialogue_engine="h3_native"`, set `source_clip_path=None` (keep `source_video_path` and
    `source_frame_path` as reference to avoid accidental Wan VACE fallback), and default
    `clip_route="ref2va"` when the scene has `character_refs` and `clip_route=="auto"`.
- **S2 — Selectable UNet presets for MiniMax H3 Ref2VA (global AND per scene)**:
  - Define `REF2VA_MODELS` in `comfy.py` (analogous to `CONTINUUM_MODELS`):
    - `"prism"`: `PRISM_DMAD_PDMD_int8.safetensors` (8 steps, `euler`/`beta`, Turbo OFF — fast balanced default).
    - `"nvfp4"`: `minimax_h3_ref2va_pruned_nvfp4.safetensors` (20 steps with `hq=True` / 4-step turbo LoRA with
      `hq=False`, `res_multistep`/`simple` — max VFX/physics fidelity).
    - `"singularity"`: `Minimax-h3_SingularityV3_x_10ErosMaxRaw_ref2va_TurboFusion8s_pruned_int8_convrot.safetensors`
      (8 steps, `euler`/`beta`, Turbo OFF — drama/portraits).
  - Expose `--h3-model` / `h3_model: Literal["workflow", "prism", "nvfp4", "singularity"] = "workflow"` in
    `patch_minimax_h3_ref2va_workflow`, `render_clips`, `cli.render`, `cli.build`, `mcp_server.render_episode`,
    `mcp_server.build_episode`, `api.RenderBody` and `capabilities.py`. `"workflow"` (default) does not alter the
    on-disk JSON; a preset patches `UNETLoader`, `KSamplerSelect`, `BasicScheduler`, the `Int (Full)` steps node and
    `Boolean (Turbo mode)`.
  - Scene-level override `h3_model: Literal["auto", "workflow", "prism", "nvfp4", "singularity"] = "auto"` on
    `Scene` (`schemas.py` + `edits.py` whitelisted, also a `clip_status` needs_redo trigger), overriding the
    global preset per scene when not `"auto"` (e.g. `"singularity"` for dialogue/portrait scenes, `"nvfp4"` for
    VFX/climax scenes in the same `studio render`). Implemented with the explicit `"auto"` sentinel instead of
    `None` to mirror the `clip_route` convention; old manifests load unchanged.
- **S3 — Keep leaky-2D / static-VFX `env_*.png` plates out of Ref2VA**:
  - `comfy.py`: strip `"anime"`, `"manga"`, `"cel-shaded"`, `"2d"` tokens from `color_atmosphere` before stamping
    it in `render_environments`; reinforce `ENV_SAFE_NEGATIVE` with
    `"neon puddles, glowing paint, energy beam, laser beam, medieval castle, fairytale castle"` (unless the
    description explicitly asks for a castle).
  - Add `use_env_plate: bool = True` to `Scene` (`schemas.py`, `edits.py` whitelisted, default `True` for full
    backwards compatibility): when `False`, `_render_one_clip_h3_ref2va` omits uploading `env_<location_id>.png`,
    does not add it to the `h3_script`, and the slot is not counted in `_lint_h3_script_picture_range`.
- **S4 — Anti-2D-leak rules + optical VFX physics in `prompts.py` + `linter.py`**:
  - `prompts.py` (`H3_MULTISHOT_RULES`) and `_ref2va_h3_native_script` in `comfy.py`: replace
    `"live-action anime sequence"` with `"photorealistic 35mm live-action dark-fantasy cinema footage, real human actors"`.
    Add explicit **Optical VFX Physics** guidance (overexposed white plasma core, translucent ionized corona,
    horizontal anamorphic lens flare, heat-haze refraction, Mach cones, specular bounce light on wet surfaces,
    water vaporization) and the strict rule: **never list in `character_refs` a character who does not physically
    appear on camera in that scene**.
  - `linter.py`: new rule `anime_word_in_h3_script` (severity `warning` in `h3_native`): detects
    `\b(anime|manga|cel[- ]shaded)\b` inside `scene.h3_script`. New rule
    `unused_character_ref_in_h3_script` (severity `warning` in `h3_native`): when `h3_script` has `[Shot N]`,
    warns if any `<Subject N>` of `character_refs` is not mentioned inside `detailed_description`.
- **S5 — `--candidates` on all pending scenes (not just first/last)**:
  - Add `candidates_scope: Literal["bookends", "all"] = "bookends"` to `render_clips`, `cli.render`
    (`--candidates-all`), `cli.build`, `mcp_server.render_episode`, `mcp_server.build_episode`, `api.RenderBody`
    and `capabilities.py`. `"bookends"` keeps the exact current behavior; `"all"` generates N candidates for all
    scenes selected in `selected`.
- **S6 — Align the stale linter error** (follow-up accepted by user): `_lint_h3_native_blocks` messages still say
  "native mode renders 2-4 multi-shot blocks" / "8.0-12.0 s each"; align with the duration-scaled 2-8 block budget.

## Tasks

- T1 (S1) from-video dialogue_engine end-to-end — inline — done (S1 tests: extract max_seg_sec, plan stamping x3, CLI x3, MCP x3, API x1; 482 passed on touched files)
- T2 (S2) REF2VA_MODELS presets global + per scene — inline — done (preset pinning x3, nvfp4 turbo contract x2, distilled both-routes x4, unknown-preset, workflow-default disk pin, per-scene override via render_clips, help x2, CLI render/build forwarding x2, MCP passthrough/validation x4, schema roundtrip, edits whitelist+clip flip; 1670 passed / 1 skipped, ruff clean)
- T3 (S3) env plate leak guards + use_env_plate — inline — done (helper token-strip cases, atmosphere stamping x2 cleaned, castle exception helper, ENV_SAFE_NEGATIVE VFX tail, render skip with plate on disk, schema default+roundtrip, edits whitelist+clip flip, linter slot shrink x1; 313 passed on touched files, ruff clean)
- T4 (S4) anti-2D prompts + 2 linter rules — inline — done (phrase replaced in prompts.py + comfy mechanical summary; ON-CAMERA CAST ONLY bullet; OPTICAL VFX PHYSICS block; linter `anime_word_in_h3_script` + `unused_character_ref_in_h3_script` registered; prompt-surface test, linter tests x7, summary pin; 216 passed on touched files, ruff clean)
- T5 (S5) candidates_scope bookends/all — inline — done (render_clips param+validation+`"all"` = `set(selected)`; cli.render/build `--candidates-all`; mcp render_episode/build_episode param+validation+forwarding; api RenderBody/BuildBody Literal; capabilities `candidates_scope` entry; 8 tests: scope validation x2, all-covers-every-scene 18 renders, help x2, CLI render/build forwarding x2, MCP render/build forwarding x2, MCP rejects, API body+422; 198 passed on touched files, ruff clean)
- T6 (S6) align stale linter message — inline — done (both `_lint_h3_native_blocks` messages now cite the duration-scaled 2-8 budget and the current ~5-15 s beat band; existing test extended with wording assertions; 86 linter tests pass)
- T7 full verification (pytest + ruff) + report — inline — done (1698 passed / 1 skipped, ruff clean; one T3-era test in test_chained_hybrid_routes.py realigned to the dynamic `_env_safe_negative` castle blockers)

## Log

L1 (user request, verbatim, 2026-12-31): "Necesito aplicar 5 mejoras de raíz en `anime-ai-studio` basadas en
hallazgos de producción reales en RTX 5090 (Black Clover `asta_yuno_vs_licht_canon`). Mantén todos los tests
existentes en verde (`uv run pytest`) y `uv run ruff check src tests` limpio, añadiendo tests unitarios para cada
cambio. [S1-S5 exactly as captured in Specs above, including exact model filenames, parameter signatures, rule
names/regexes and example strings] Verifica con `uv run pytest` y `uv run ruff check src tests` y repórtame el
resumen de archivos modificados y tests añadidos. y si alinea el error del linter"

L2: feature document created; mapping current surfaces before first source write.

L3 (2026-12-31): T2 done. `REF2VA_MODELS` + `_Ref2VAPreset` in comfy.py; patcher pins
UNETLoader/KSamplerSelect/BasicScheduler/Int (Full)/Int (Lightning LoRA) BEFORE the distilled
guard (prism→"prism" marker→Turbo OFF; singularity→"turbofusion"→OFF; nvfp4→no marker→Turbo=not hq);
`h3_model` threaded through render_h3_script/_render_one_clip_h3_ref2va (per-scene override, "auto"
inherits)/render_clips (validated)/cli.render+build/cli build forwards to clips render/mcp
render_episode+build_episode (both validated)/api bodies/capabilities `h3_models` catalog group.
`Scene.h3_model` default "auto" + edits whitelist + clip_status trigger. The 3 tests that failed
under the user's on-disk nvfp4 workflow edit are now preset-driven (disk-state independent);
`workflow` default keeps disk checkpoint (pinned by a dedicated test). Full suite 1670 passed /
1 skipped; ruff clean. Next: T3.

L4 (2026-12-31): T3 done. `_2D_STYLE_TOKEN_RE` + `_strip_2d_style_tokens` in comfy.py (regex
`\b(anime|manga|cel[-\s]?shaded|2d)\b` IGNORECASE, comma/whitespace hygiene); applied at BOTH
atmosphere stamp sites in `render_environments` (base Z-Image plate + phase Qwen plate).
`ENV_SAFE_NEGATIVE` gains the static-VFX tail unconditionally; `_env_safe_negative(description)`
appends `medieval castle, fairytale castle` UNLESS `\bcastles?\b` matches the description
(phase plates check `spec.prompt` + base location description). `Scene.use_env_plate: bool = True`
after `h3_model`; edits whitelist + clip_status trigger. `_render_one_clip_h3_ref2va` env block
gains `and scene.use_env_plate` (no upload -> no env anchor clause, slot freed); linter
`_lint_h3_script_picture_range` counts the slot only when the plate is enabled and its message
drops the "environment plate" promise when disabled. `render_h3_script` (standalone harness, no
project) untouched by design. 313 passed on touched files; ruff clean. Next: T4.

L5 (2026-12-31): T4 done. `"live-action anime sequence"` replaced with
`"photorealistic 35mm live-action dark-fantasy cinema footage, real human actors"` in
`H3_MULTISHOT_RULES` (summary example) AND the mechanical `_ref2va_h3_native_script` summary
(kept the phrase verbatim; surrounding wording adjusted for grammar). Added to
`H3_MULTISHOT_RULES`: `ON-CAMERA CAST ONLY` bullet (never list a character in `character_refs`
who is not physically on camera — ghost faces / stray close-ups) and `OPTICAL VFX PHYSICS`
bullet (overexposed white plasma core, translucent ionized corona, horizontal anamorphic lens
flare, heat-haze refraction, Mach cones, specular bounce light on wet surfaces, water
vaporizing). Interpretation note: the VFX guidance + on-camera rule live in prompts.py (the
Director-facing instruction block); the mechanical builder only carries the phrase replacement
(injecting static creative guidance into every mechanical script would pollute non-VFX scenes).
Linter: `_lint_anime_word_in_h3_script` (`\b(?:anime|manga|cel[- ]shaded)\b` IGNORECASE, one
warning per scene listing distinct tokens) + `_lint_unused_character_ref_in_h3_script` (fires
only with `[Shot N]` markers via `_H3_SHOT_START_RE`; checks `<Subject N>` presence inside the
`detailed_description:` section extracted by `_H3_DETAILED_SECTION_RE`; lenient whole-script
fallback when the label is absent), both h3_native-gated, registered in `lint_manifest`.
216 passed on touched files; ruff clean. Next: T5.

L6 (2026-12-31): T5 done. `candidates_scope: str = "bookends"` in render_clips (validated:
"bookends"/"all"); `"all"` sets `candidate_ids = set(selected)` — every scene select_scenes
actually renders gets the N takes (an explicit --scene still narrows `selected` to that scene).
CLI: `--candidates-all` bool on render + build (render maps it to the scope string; build
forwards the bool to render). MCP: render_episode/build_episode param + "candidates_scope must
be one of: bookends, all" validation + forwarding. API: RenderBody/BuildBody
`Literal["bookends", "all"] = "bookends"` (model_dump forwards through submit_job).
capabilities.py: `candidates_scope` catalog entry in quality_and_selection. Tests: scope
validation (comfy + MCP build), all-covers-every-scene (6 scenes x 3 = 18 prompts, all
best-of-3, meta for every scene), help visibility x2, CLI render forwarding (bookends default
+ all), CLI build forwarding, MCP render forwarding, MCP build forwarding, MCP rejects, API
body defaults/422/forwarding. 198 passed on touched files; ruff clean. Next: T6.

L7 (2026-12-31): T6+T7 done. T6: both `_lint_h3_native_blocks` messages aligned with the
duration-scaled budget — the flood message now says "2-8 duration-scaled multi-shot blocks"
and "~5-15 s each" (was "2-4" / "8.0-12.0 s"); the micro-cut message cites "~5-15 s" beats
(was "8.0-12.0 s multi-shot beats"). The existing linter test extended with wording
assertions ("~5-15 s" present, "8.0-12.0"/"2-4" absent on both branches); 86 linter tests
pass. T7: full `uv run pytest` = 1698 passed / 1 skipped; `uv run ruff check src tests`
clean. One failure surfaced and was fixed: `test_render_environments_derives_phase_from_base_plate`
compared the phase negative prompt against the static `ENV_SAFE_NEGATIVE`, but T3 made it
dynamic (`_env_safe_negative` appends the castle blockers unless the description mentions a
castle); the test now pins the helper output for the phase's combined description plus the
startswith/castle-blocker assertions. Feature complete: S1-S6 implemented, all tasks done.
Disk-state note preserved: `workflows/minimax_h3_ref2va_api.json` carries the user's uncommitted
nvfp4 experiment (backup `workflows/minimax_h3_ref2va_singularity_backup.json` == committed HEAD);
restore with `git checkout workflows/minimax_h3_ref2va_api.json`.