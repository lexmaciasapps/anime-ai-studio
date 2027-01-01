# World-state continuity contract (Bloque B)

Objective: per-scene `WorldState` continuity contract + 4 deterministic anti-hallucination
linter rules + forensic multi-frame VLM extraction for v2v source segments + a 6-frame
detailed clip-audit critic with world_state awareness. Branch: `main`. Delivery: work-unit
commits at the end (user-authorized "al final haz commit de todo"). Test runner:
`uv run pytest` + `uv run ruff check src tests`.

## Specs

- S1: `schemas.py` — `CharacterWorldState` (location, altitude Literal
  `grounded|airborne|submerged|unknown` default `unknown`, form, weapon, on_screen=True,
  facing) and `WorldState` (environment_zone, characters dict keyed by `slugify_name`,
  allies/opponents `list[list[str]]`, transition_delta); `Scene.world_state: WorldState | None = None`.
  100% backward compatible: old manifests without the field load unchanged.
- S2: `edits.py` — `"world_state"` whitelisted in `SCENE_UPDATABLE_FIELDS` + added to
  `STATUS_TRIGGERS` for both `image_status` and `clip_status`.
- S3: `gemini_director.py` — `GeminiCharacterWorldState`/`GeminiWorldState`
  Developer-API-safe models (lists of objects, NEVER open dicts), `GeminiPlannedScene.world_state`,
  clean slugified conversion in `plan_to_manifest`.
- S4: `linter.py` — 4 error-severity rules, all no-op when `scene.world_state is None`:
  `spatial_teleport_violation` (prompt location vs altitude, e.g. "standing on the roof"
  with altitude=grounded), `equipment_contradiction` (contract says no weapon but the
  prompt mentions one, respecting `_find_positive_token` negations and armed castmates),
  `friendly_fire_contradiction` (declared allies attacked in prompt/motion),
  `offscreen_character_in_refs` (on_screen=False yet in character_refs or image_prompt).
  All registered in `lint_manifest()`.
- S5: `vision.py` — `FORENSIC_PROMPT` (strict JSON, `max_new_tokens=RECONCILE_MAX_NEW_TOKENS`)
  over 3 uncropped frames; `describe_segment_forensics(frame_groups, *, settings, model,
  processor, no_unload)` with the same VRAM discipline as `describe_frames`, single model
  load, fail-open to `{}` on any error; `CLIP_AUDIT_FRAME_RATIOS_DETAILED = (0.05, 0.24,
  0.42, 0.62, 0.80, 0.95)`; `detailed: bool = False` param on `audit_clips`;
  `CLIP_AUDIT_DEFECTS` extended with `"world_state_mismatch"`; world_state facts injected
  in `_clip_audit_context`.
- S6: `v2v.py` — `forensic_vision: bool = False` on `segment_source_video`; when True,
  extract 3 frames at 15%/50%/85% per segment, run forensics, attach `forensic_hint` dict
  + enrich `visual_hint`.
- S7: `prompts.py` — world_state coherence section in `H3_MULTISHOT_RULES` +
  `DIRECTOR_SYSTEM_PROMPT`; `capabilities.py` — document in `casting_and_continuity`.
- S8: `cli.py` — `--forensic-vision` flag on `from_video` wired to the local route.
- S9: tests — Pydantic validation (slug keys, None back-compat), each of the 4 linter
  rules (positive AND negation/negative cases), `describe_segment_forensics` (mocked VLM,
  valid JSON + fail-open on garbage), `segment_source_video(..., forensic_vision=True)`,
  `audit_clips` with world_state → `"world_state_mismatch"` → `clip_status="needs_redo"`.
  `uv run pytest` and `uv run ruff check src tests` fully green.
- S10: commit everything at the end (Bloque A pending work + Bloque B), conventional
  commits, no AI attribution.

## Tasks

- T1 (S1,S2,S3): contract models + edits whitelist + Gemini boundary — inline — DONE
  (schemas.py CharacterWorldState/WorldState + before-validator slug keys; edits.py
  whitelist + STATUS_TRIGGERS; gemini_director.py Gemini models + _world_state_payload)
- T2 (S4): 4 linter rules + registry — inline — DONE
  (spatial_teleport_violation, equipment_contradiction, friendly_fire_contradiction,
  offscreen_character_in_refs; negation-aware helpers; registered in lint_manifest)
- T3 (S5,S6): forensic vision + detailed clip audit — inline — DONE
  (FORENSIC_PROMPT + describe_segment_forensics fail-open; CLIP_AUDIT_FRAME_RATIOS_DETAILED
  + detailed param + world_state_mismatch defect + context facts; v2v forensic_vision)
- T4 (S7,S8): prompts/capabilities docs + CLI flag — inline — DONE
  (prompts.py WORLD STATE sections in CINEMATIC_CONTINUITY_RULES + H3_MULTISHOT_RULES;
  capabilities.py world_state/forensic_vision options; cli.py --forensic-vision;
  mcp_server.py forensic_vision param; --no-vision skips every VLM pass)
- T5 (S9): tests + green suite — inline — DONE
  (test_world_state.py 15 tests; test_linter.py +17 Bloque B tests; test_vision_v2v.py
  +8 forensic + CLI/MCP flag tests; test_clip_qa.py +3 detailed-audit tests;
  1758 passed / 1 skipped; ruff clean. Fixes during T5: Gemini docstring leaked the
  literal 'additionalProperties' token into the schema guard test; CLI/MCP tests
  reused the same idea slug across runs -> distinct ideas.)
- T6 (S10): commits — inline — DONE
  (commit 4062011 on main: "feat(studio): ref2va/H3 native hardening + world-state
  continuity contract" — 30 files, +5453/-146; Bloque A + B in one commit because the
  two blocks share interleaved hunks in cli.py/prompts.py/schemas.py/linter.py/etc.
  Excluded from the commit: workflows/minimax_h3_ref2va_api.json (the user's nvfp4
  disk experiment per the Bloque A doc, restorable via git checkout), patch_*.py,
  plan_asta_yuno_licht_canon.json, workflows/minimax_h3_ref2va_singularity_backup.json.
  RDD assess (base 4f7ed79, committed-only, untracked excluded): medium / under_budget,
  review_due=false -> no review lifecycle; reviewed boundary stays pending at 4f7ed79.)

## Log

L1 (2027-01-01): user spec (verbatim intent): "Implementar 'Bloque B' … contrato de
continuidad por escena WorldState, 4 reglas nuevas del linter, extracción forense
multi-frame en vision.py para segmentos v2v, y critic de auditoría de clips detallado.
Regla estricta: 100% backward compatible … al final haz commit de todo." Verified absent
from the tree before starting (no WorldState/world_state/forensic symbols anywhere).

L2 (2027-01-01): T1-T5 complete. Backward compat verified end to end: world_state=None
is a no-op in all 4 linter rules, the audit keeps the historical 3-frame/5-defect shape
when detailed=False, forensic_vision=False keeps the exact Bloque 7/8 segment shape.
Suite: 1758 passed, 1 skipped; ruff check src tests clean. Two test-only fixes during
T5 (Gemini docstring token; slug reuse in CLI/MCP tests) plus one fixture duration fix
(ProjectManifest requires total >= 15s). Next: T6 commit everything (Bloque A + B).

L3 (2027-01-01): T6 done. Commit 4062011 (main) carries Bloque A + Bloque B together
(30 files, +5453/-146): the two blocks share interleaved hunks in cli.py, prompts.py,
schemas.py, linter.py, mcp_server.py, capabilities.py and shared test files, so a
hunk-surgery split would risk commits that do not pass tests. Left uncommitted on
purpose: workflows/minimax_h3_ref2va_api.json (the user's nvfp4 disk experiment per the
Bloque A doc L7; restore with git checkout), patch_*.py, plan_asta_yuno_licht_canon.json
and the singularity workflow backup. RDD assess on 4f7ed79..4062011 (untracked excluded):
medium / under_budget, review_due=false — no review lifecycle; the reviewed boundary
stays pending at 4f7ed79 until a high-risk commit or an explicit user request.
Feature COMPLETE: S1-S10 implemented and verified.