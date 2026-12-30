# MiniMax H3 Continuum reel integration

One long continuous reel per project through ComfyUI-H3-Continuum-EZ
(`studio continuum`), plus a softer `blockbuster_vfx` cinema grade.
Branch: main (user pushes). Delivery: single-branch work-unit commits.
Tests: `uv run pytest -q`; lint: `uv run ruff check .`.

## Specs

- S1: `workflows/minimax_h3_continuum_api.json` — API-format graph mirroring
  the official FastH3 Continuum-EZ example (verified node-by-node), minus
  prompt_clip / CreateVideo / switch / latent upscaler; only model filenames
  verified on disk; flat dot-key DynamicCombo serialization for the sparse
  attention selector.
- S2: `src/studio/comfy.py` — `CONTINUUM_WORKFLOW`, `CONTINUUM_MODELS`,
  `continuum_workflow_path()`, `build_continuum_timeline_json()`,
  `patch_continuum_workflow()` (deepcopy only, 100% structural `class_type`
  discovery, no hardcoded node IDs), `render_continuum_reel()`.
- S3: `studio continuum <project_dir> [--model fasth3|prism] [--seed N]
  [--no-unload]` — ComfyUI healthcheck, Strata unload, `free_comfyui` in
  finally, model validation, printed output/report paths.
- S4: `GRADE_PRESETS["blockbuster_vfx"]` softened to exactly
  `eq=contrast=1.05:saturation=1.06:gamma=1.01,unsharp=5:5:0.22:5:5:0.0`.
- S5: unit tests — timeline builder validated against the custom-node
  validator when importable (else replicated key checks); patcher purity +
  per-model `unet_name`/attention mode; workflow JSON loads with coherent
  links to SaveVideo; updated grade string.

## Tasks

- T1 (S1,S2): workflow JSON + continuum constants/builder/patcher + tests —
  inline — DONE (e085646): 12-node API workflow validated against the
  official FastH3 example; builder + patcher + 24 tests green.
- T2 (S2,S3): `render_continuum_reel` + CLI command + tests — inline —
  DONE (e085646): upload -> queue -> wait (7200s deadline) -> download +
  best-effort `continuum_report.txt`; `studio continuum` CLI with
  preflight/unload/free_comfyui.
- T3 (S4): grade softening + test — inline — DONE (d5d6a56): exact string
  pinned in both grade tests.
- T4 (S5): full suite + ruff green — inline — DONE: 1515 passed, ruff clean.

## Log

L1 (2026-12-29): user's 6-step plan: integrate ComfyUI-H3-Continuum-EZ as an
optional `studio continuum` command (`--model fasth3|prism`) rendering one
long continuous reel via `timeline_json`; verify the EXACT schema — "NO
adivines ningún campo"; build the API workflow with installed models only;
comfy.py helpers; CLI; soften `blockbuster_vfx`; unit tests. Work inline, no
subagents. Commit on main with explicit paths; user pushes.

L2: exploration complete (plan.py schema-1 contract, Engine/Timeline
INPUT_TYPES, DynamicCombo flat dot-keys, model filenames on disk, example
topology). Implementation starts.

L3 (2026-12-29): delivered. Commits: e085646 (continuum backend + workflow +
CLI + 24 tests), d5d6a56 (blockbuster_vfx grade softening). Full suite
1515 passed, ruff clean. Verified details worth remembering:
- The node's `assemble_prompt` auto-binds active pictures the prompt never
  mentions (definitions/retention wrapper), so the builder only rewrites
  `<Picture N>` tokens that actually exist — no synthetic bindings.
- `_MIN_SCENES = 4` for tts manifests: test fixtures need >=4 scenes.
- `duration_sec` schema cap is 15.0s, so the builder's 3600s total guard is
  only reachable by monkeypatch (defensive, still tested).
- Timeline placeholder in the workflow JSON carries `output_mode`/
  `prompt_source` so it is a faithful schema-1 skeleton (the patcher
  replaces it wholesale anyway).
- Foreign files left untouched as always: `Bloque1-prompt.txt` deletion,
  `workflows/minimax_h3_ref2va_api.json`, `minimax_h3_ref2va_nvfp4_backup.json`.